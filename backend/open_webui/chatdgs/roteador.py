"""Roteador ChatDGS: escolhe qual modelo do Ollama responde ao modelo virtual "ChatDGS Auto".

Tudo aqui só age com CHATDGS_ROTEADOR=true. Sem isso, as funções de entrada devolvem
valores neutros sem fazer nenhuma chamada externa.

Variáveis de ambiente:
  CHATDGS_ROTEADOR          "true" liga o roteador.
  CHATDGS_OLLAMA_URL        URL do Ollama usada pelo orquestrador.
  CHATDGS_MODELOS           JSON com as chaves geral, codigo, imagem, raciocinio.
  CHATDGS_TIMEOUT           segundos de espera pelo orquestrador (padrão 30).
"""

import json
import logging
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Callable, Optional

import aiohttp

log = logging.getLogger(__name__)

ID_MODELO_VIRTUAL = 'chatdgs-auto'
NOME_MODELO_VIRTUAL = 'ChatDGS Auto'

OLLAMA_URL_PADRAO = 'http://10.61.140.35:11434'
TIMEOUT_PADRAO = 30.0
MODELOS_PADRAO = {
    'geral': 'qwen3:14b',
    'codigo': 'qwen2.5-coder:14b',
    'imagem': 'gemma3:12b',
    'raciocinio': 'gpt-oss:20b',
}
# O que o orquestrador pode devolver; "imagem" é decidida em código, nunca por ele.
CATEGORIAS_ORQUESTRADOR = ('geral', 'codigo', 'raciocinio')

ARQUIVO_PROMPT = Path(__file__).with_name('prompt_orquestrador.txt')
MENSAGENS_DE_CONTEXTO = 6
LIMITE_CARACTERES_POR_MENSAGEM = 1500

_modelo_registrado = False


# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------


def roteador_ativo() -> bool:
    return os.getenv('CHATDGS_ROTEADOR', '').strip().lower() == 'true'


def obter_ollama_url() -> str:
    return (os.getenv('CHATDGS_OLLAMA_URL') or OLLAMA_URL_PADRAO).strip().rstrip('/')


def obter_timeout() -> float:
    try:
        return float(os.getenv('CHATDGS_TIMEOUT') or TIMEOUT_PADRAO)
    except ValueError:
        log.warning('ChatDGS roteador: CHATDGS_TIMEOUT inválido, usando %ss', TIMEOUT_PADRAO)
        return TIMEOUT_PADRAO


def obter_modelos() -> dict[str, str]:
    """Mapeamento categoria -> modelo; chaves ausentes ou inválidas ficam com o padrão."""
    modelos = dict(MODELOS_PADRAO)
    bruto = os.getenv('CHATDGS_MODELOS', '').strip()
    if not bruto:
        return modelos
    try:
        configurado = json.loads(bruto)
    except json.JSONDecodeError:
        log.warning('ChatDGS roteador: CHATDGS_MODELOS não é um JSON válido, usando o mapeamento padrão')
        return modelos
    if not isinstance(configurado, dict):
        log.warning('ChatDGS roteador: CHATDGS_MODELOS deve ser um objeto JSON, usando o mapeamento padrão')
        return modelos
    for categoria in MODELOS_PADRAO:
        valor = configurado.get(categoria)
        if isinstance(valor, str) and valor.strip():
            modelos[categoria] = valor.strip()
    return modelos


def carregar_prompt() -> str:
    # Lido a cada chamada para que edições no arquivo valham sem reiniciar o servidor.
    return ARQUIVO_PROMPT.read_text(encoding='utf-8')


# ---------------------------------------------------------------------------
# Leitura das mensagens
# ---------------------------------------------------------------------------


def _texto_da_mensagem(mensagem: dict) -> str:
    conteudo = mensagem.get('content')
    if isinstance(conteudo, str):
        return conteudo
    if isinstance(conteudo, list):
        partes = [
            parte.get('text', '')
            for parte in conteudo
            if isinstance(parte, dict) and parte.get('type') == 'text' and isinstance(parte.get('text'), str)
        ]
        return '\n'.join(partes)
    return ''


def tem_imagem(mensagem: Optional[dict]) -> bool:
    """Reconhece imagens nos formatos do frontend, do banco e do Ollama nativo."""
    if not isinstance(mensagem, dict):
        return False

    conteudo = mensagem.get('content')
    if isinstance(conteudo, list):
        for parte in conteudo:
            if isinstance(parte, dict) and parte.get('type') in ('image_url', 'image', 'input_image'):
                return True

    if mensagem.get('images'):
        return True

    for arquivo in mensagem.get('files') or []:
        if not isinstance(arquivo, dict):
            continue
        if arquivo.get('type') == 'image':
            return True
        tipo = (
            arquivo.get('content_type')
            or ((arquivo.get('file') or {}).get('meta') or {}).get('content_type')
            or (arquivo.get('meta') or {}).get('content_type')
            or ''
        )
        if isinstance(tipo, str) and tipo.startswith('image/'):
            return True

    return False


def ultima_mensagem_do_usuario(mensagens: list[dict]) -> Optional[dict]:
    for mensagem in reversed(mensagens or []):
        if isinstance(mensagem, dict) and mensagem.get('role') == 'user':
            return mensagem
    return None


def _encurtar(texto: str) -> str:
    texto = texto.strip()
    if len(texto) <= LIMITE_CARACTERES_POR_MENSAGEM:
        return texto
    metade = LIMITE_CARACTERES_POR_MENSAGEM // 2
    return f'{texto[:metade]}\n[...]\n{texto[-metade:]}'


def montar_entrada_orquestrador(mensagens: list[dict]) -> str:
    conversa = [m for m in mensagens or [] if isinstance(m, dict) and m.get('role') in ('user', 'assistant')]
    ultima = ultima_mensagem_do_usuario(conversa)
    if ultima is None:
        return ''
    indice = max(i for i, m in enumerate(conversa) if m is ultima)
    anteriores = conversa[max(0, indice - MENSAGENS_DE_CONTEXTO) : indice]

    linhas = ['<historico>']
    for mensagem in anteriores:
        papel = 'usuario' if mensagem.get('role') == 'user' else 'assistente'
        linhas.append(f'[{papel}] {_encurtar(_texto_da_mensagem(mensagem))}')
    linhas.append('</historico>')
    linhas.append('')
    linhas.append('<ultima_mensagem>')
    linhas.append(_encurtar(_texto_da_mensagem(ultima)))
    linhas.append('</ultima_mensagem>')
    linhas.append('')
    linhas.append('Categoria (geral, codigo ou raciocinio):')
    return '\n'.join(linhas)


# ---------------------------------------------------------------------------
# Orquestrador
# ---------------------------------------------------------------------------


def normalizar_categoria(resposta: Optional[str]) -> str:
    """Converte a resposta do orquestrador em categoria válida; qualquer outra coisa vira "geral"."""
    if not isinstance(resposta, str):
        return 'geral'
    texto = re.sub(r'<think>.*?</think>', '', resposta, flags=re.DOTALL | re.IGNORECASE)
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode('ascii')
    palavras = re.findall(r'[a-z]+', texto.lower())
    if len(palavras) != 1:
        return 'geral'
    return palavras[0] if palavras[0] in CATEGORIAS_ORQUESTRADOR else 'geral'


async def chamar_orquestrador(modelo: str, prompt_sistema: str, entrada: str) -> str:
    """Uma chamada /api/chat ao Ollama, sem thinking e com temperatura 0. Levanta exceção em falha."""
    corpo = {
        'model': modelo,
        'messages': [
            {'role': 'system', 'content': prompt_sistema},
            {'role': 'user', 'content': entrada},
        ],
        'stream': False,
        'think': False,
        'options': {'temperature': 0, 'num_predict': 10},
    }
    timeout = aiohttp.ClientTimeout(total=obter_timeout())
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as sessao:
        async with sessao.post(f'{obter_ollama_url()}/api/chat', json=corpo) as resposta:
            resposta.raise_for_status()
            dados = await resposta.json()
    return ((dados or {}).get('message') or {}).get('content') or ''


async def classificar(mensagens: list[dict], modelos: dict[str, str]) -> str:
    """Pergunta ao orquestrador. Nunca levanta exceção: em qualquer falha devolve "geral"."""
    try:
        entrada = montar_entrada_orquestrador(mensagens)
        if not entrada:
            return 'geral'
        resposta = await chamar_orquestrador(modelos['geral'], carregar_prompt(), entrada)
    except Exception as e:
        # Só o tipo e a mensagem do erro: nunca o conteúdo da conversa.
        log.error('ChatDGS roteador: falha no orquestrador (%s: %s), usando "geral"', type(e).__name__, e)
        return 'geral'

    categoria = normalizar_categoria(resposta)
    if categoria == 'geral' and not re.fullmatch(r'\W*geral\W*', resposta or '', re.IGNORECASE):
        log.warning(
            'ChatDGS roteador: resposta vazia ou fora das categorias (%d caracteres), usando "geral"',
            len(resposta or ''),
        )
    return categoria


async def decidir(
    mensagens: list[dict],
    eh_tarefa: bool = False,
    modelo_existe: Optional[Callable[[str], bool]] = None,
) -> tuple[str, str]:
    """Devolve (categoria, modelo). Regras, em ordem:

    1. tarefas de fundo (título, tags, sugestões) vão para "geral" sem classificar;
    2. imagem na última mensagem do usuário -> "imagem", sem chamar o orquestrador;
    3. o orquestrador decide entre geral, codigo e raciocinio; falha ou resposta inválida -> "geral".
    """
    inicio = time.perf_counter()
    modelos = obter_modelos()

    if eh_tarefa:
        categoria = 'geral'
    elif tem_imagem(ultima_mensagem_do_usuario(mensagens)):
        categoria = 'imagem'
    else:
        categoria = await classificar(mensagens, modelos)

    modelo = modelos[categoria]
    if modelo_existe is not None and categoria != 'geral' and not modelo_existe(modelo):
        log.warning('ChatDGS roteador: modelo %s (%s) não está disponível, usando "geral"', modelo, categoria)
        categoria, modelo = 'geral', modelos['geral']

    duracao_ms = (time.perf_counter() - inicio) * 1000
    log.info(
        'ChatDGS roteador: categoria=%s modelo=%s classificacao_ms=%.0f%s',
        categoria,
        modelo,
        duracao_ms,
        ' (tarefa de fundo)' if eh_tarefa else '',
    )
    return categoria, modelo


# ---------------------------------------------------------------------------
# Pontos de entrada usados pelo código do Open WebUI
# ---------------------------------------------------------------------------


async def resolver(request, model_id: str, form_data: dict) -> Optional[str]:
    """Chamado em resolve_router_model. Devolve o modelo escolhido, ou None se não for o ChatDGS Auto."""
    if model_id != ID_MODELO_VIRTUAL or not roteador_ativo():
        return None

    modelos = obter_modelos()
    try:
        metadados = form_data.get('metadata') or {}
        eh_tarefa = bool(metadados.get('task') or metadados.get('task_body'))
        disponiveis = request.app.state.MODELS

        def modelo_existe(modelo: str) -> bool:
            return disponiveis.get(modelo) is not None

        _, modelo = await decidir(form_data.get('messages') or [], eh_tarefa, modelo_existe)
        return modelo
    except Exception as e:
        log.error('ChatDGS roteador: erro inesperado (%s: %s), usando "geral"', type(e).__name__, e)
        return modelos['geral']


def descricao_modelo_virtual() -> dict:
    return {
        'id': ID_MODELO_VIRTUAL,
        'name': NOME_MODELO_VIRTUAL,
        'info': {
            'meta': {
                'description': 'Escolhe automaticamente o melhor modelo para cada mensagem.',
                # O frontend bloqueia anexar imagens se vision for false; as demais ficam no padrão (ligadas).
                'capabilities': {'vision': True},
            },
        },
        'object': 'model',
        'created': 0,
        'owned_by': 'router',
        'router': True,
    }


async def _garantir_registro() -> None:
    """Cria uma vez o registro do modelo no banco, para que o acesso de usuários comuns seja configurável."""
    global _modelo_registrado
    if _modelo_registrado:
        return
    try:
        from open_webui.models.users import Users
        from open_webui.utils.router_models import get_or_create_model

        dono = await Users.get_super_admin_user()
        if not dono:
            return  # Ainda sem administrador; tenta de novo no próximo carregamento.
        await get_or_create_model({'id': ID_MODELO_VIRTUAL, 'name': NOME_MODELO_VIRTUAL}, dono.id)
        _modelo_registrado = True
    except Exception as e:
        log.error('ChatDGS roteador: não foi possível registrar o modelo virtual (%s: %s)', type(e).__name__, e)


async def modelos_virtuais() -> list[dict]:
    """Chamado em get_all_models. Lista vazia quando o roteador está desligado."""
    if not roteador_ativo():
        return []
    await _garantir_registro()
    return [descricao_modelo_virtual()]
