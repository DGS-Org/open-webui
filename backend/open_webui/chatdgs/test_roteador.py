"""Testes do roteador ChatDGS. Não dependem do Ollama real.

Rodar a partir de backend/:
    python -m pytest open_webui/chatdgs/test_roteador.py -v
"""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from open_webui.chatdgs import roteador

MENSAGEM_TEXTO = [{'role': 'user', 'content': 'corrige essa função Python que dá erro'}]
MENSAGEM_COM_IMAGEM = [
    {
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'o que tem nesta foto?'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
        ],
    }
]


@pytest.fixture(autouse=True)
def ambiente(monkeypatch):
    monkeypatch.setenv('CHATDGS_ROTEADOR', 'true')
    monkeypatch.delenv('CHATDGS_MODELOS', raising=False)
    monkeypatch.delenv('CHATDGS_OLLAMA_URL', raising=False)
    monkeypatch.delenv('CHATDGS_TIMEOUT', raising=False)
    monkeypatch.setattr(roteador, '_modelo_registrado', False)


@pytest.fixture
def orquestrador(monkeypatch):
    mock = AsyncMock(return_value='geral')
    monkeypatch.setattr(roteador, 'chamar_orquestrador', mock)
    return mock


def requisicao_falsa(modelos_disponiveis):
    modelos = {modelo: {'id': modelo} for modelo in modelos_disponiveis}
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(MODELS=modelos)))


# --- Regras obrigatórias -----------------------------------------------------


@pytest.mark.asyncio
async def test_imagem_escolhe_imagem_sem_chamar_orquestrador(orquestrador):
    categoria, modelo = await roteador.decidir(MENSAGEM_COM_IMAGEM)
    assert (categoria, modelo) == ('imagem', 'gemma3:12b')
    orquestrador.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'mensagem',
    [
        {'role': 'user', 'content': 'veja', 'files': [{'type': 'image', 'url': '/api/v1/files/1'}]},
        {'role': 'user', 'content': 'veja', 'files': [{'type': 'file', 'file': {'meta': {'content_type': 'image/jpeg'}}}]},
        {'role': 'user', 'content': 'veja', 'images': ['AAAA']},
    ],
)
async def test_imagem_nos_formatos_do_banco_e_do_ollama(orquestrador, mensagem):
    categoria, _ = await roteador.decidir([mensagem])
    assert categoria == 'imagem'
    orquestrador.assert_not_called()


@pytest.mark.asyncio
async def test_imagem_em_mensagem_antiga_nao_conta(orquestrador):
    mensagens = MENSAGEM_COM_IMAGEM + [{'role': 'assistant', 'content': 'um gato'}, *MENSAGEM_TEXTO]
    orquestrador.return_value = 'codigo'
    categoria, _ = await roteador.decidir(mensagens)
    assert categoria == 'codigo'
    orquestrador.assert_awaited_once()


@pytest.mark.asyncio
async def test_orquestrador_devolve_codigo(orquestrador):
    orquestrador.return_value = 'codigo'
    categoria, modelo = await roteador.decidir(MENSAGEM_TEXTO)
    assert (categoria, modelo) == ('codigo', 'qwen2.5-coder:14b')
    modelo_chamado, prompt, entrada = orquestrador.await_args.args
    assert modelo_chamado == 'qwen3:14b'
    assert prompt == roteador.carregar_prompt()
    assert 'corrige essa função Python' in entrada


@pytest.mark.asyncio
@pytest.mark.parametrize('resposta', ['Código.', ' RACIOCÍNIO\n', '<think></think>codigo'])
async def test_variacoes_aceitas(orquestrador, resposta):
    orquestrador.return_value = resposta
    categoria, _ = await roteador.decidir(MENSAGEM_TEXTO)
    assert categoria in ('codigo', 'raciocinio')


@pytest.mark.asyncio
@pytest.mark.parametrize('resposta', ['banana', '', 'imagem', 'codigo ou raciocinio', 'A categoria é codigo', None])
async def test_resposta_fora_da_lista_vira_geral(orquestrador, resposta, caplog):
    orquestrador.return_value = resposta
    with caplog.at_level(logging.WARNING, logger=roteador.log.name):
        categoria, modelo = await roteador.decidir(MENSAGEM_TEXTO)
    assert (categoria, modelo) == ('geral', 'qwen3:14b')
    assert 'fora das categorias' in caplog.text


@pytest.mark.asyncio
async def test_timeout_vira_geral_e_registra_log(orquestrador, caplog):
    orquestrador.side_effect = asyncio.TimeoutError()
    with caplog.at_level(logging.INFO, logger=roteador.log.name):
        categoria, modelo = await roteador.decidir(MENSAGEM_TEXTO)
    assert (categoria, modelo) == ('geral', 'qwen3:14b')
    erros = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(erros) == 1 and 'TimeoutError' in erros[0].getMessage()


@pytest.mark.asyncio
async def test_roteador_desligado_nao_faz_chamada_extra(orquestrador, monkeypatch):
    sessao = AsyncMock(side_effect=AssertionError('não deveria abrir conexão'))
    monkeypatch.setattr(roteador.aiohttp, 'ClientSession', sessao)
    registro = AsyncMock()
    monkeypatch.setattr(roteador, '_garantir_registro', registro)

    for valor in ('false', '', '1', 'yes'):
        monkeypatch.setenv('CHATDGS_ROTEADOR', valor)
        assert await roteador.resolver(requisicao_falsa(['qwen3:14b']), 'chatdgs-auto', {'messages': MENSAGEM_TEXTO}) is None
        assert await roteador.modelos_virtuais() == []

    monkeypatch.delenv('CHATDGS_ROTEADOR')
    assert await roteador.resolver(requisicao_falsa(['qwen3:14b']), 'chatdgs-auto', {'messages': MENSAGEM_TEXTO}) is None
    assert await roteador.modelos_virtuais() == []

    orquestrador.assert_not_called()
    registro.assert_not_called()
    sessao.assert_not_called()


@pytest.mark.asyncio
async def test_mapeamento_de_chatdgs_modelos_e_respeitado(orquestrador, monkeypatch):
    monkeypatch.setenv(
        'CHATDGS_MODELOS',
        json.dumps({'geral': 'llama3:8b', 'codigo': 'deepseek-coder:6.7b', 'imagem': 'llava:13b', 'raciocinio': 'phi4:14b'}),
    )
    orquestrador.return_value = 'codigo'
    assert await roteador.decidir(MENSAGEM_TEXTO) == ('codigo', 'deepseek-coder:6.7b')
    # O orquestrador é o modelo "geral" do mapeamento.
    assert orquestrador.await_args.args[0] == 'llama3:8b'

    orquestrador.return_value = 'raciocinio'
    assert await roteador.decidir(MENSAGEM_TEXTO) == ('raciocinio', 'phi4:14b')
    assert await roteador.decidir(MENSAGEM_COM_IMAGEM) == ('imagem', 'llava:13b')

    orquestrador.side_effect = RuntimeError('falhou')
    assert await roteador.decidir(MENSAGEM_TEXTO) == ('geral', 'llama3:8b')


def test_mapeamento_parcial_ou_invalido_usa_padrao(monkeypatch):
    monkeypatch.setenv('CHATDGS_MODELOS', '{"codigo": "outro:7b"}')
    assert roteador.obter_modelos() == {**roteador.MODELOS_PADRAO, 'codigo': 'outro:7b'}
    monkeypatch.setenv('CHATDGS_MODELOS', 'isto não é json')
    assert roteador.obter_modelos() == roteador.MODELOS_PADRAO
    monkeypatch.setenv('CHATDGS_MODELOS', '["qwen3:14b"]')
    assert roteador.obter_modelos() == roteador.MODELOS_PADRAO


# --- Ponto de entrada --------------------------------------------------------


@pytest.mark.asyncio
async def test_resolver_ignora_outros_modelos(orquestrador):
    assert await roteador.resolver(requisicao_falsa(['qwen3:14b']), 'outro-roteador', {'messages': MENSAGEM_TEXTO}) is None
    orquestrador.assert_not_called()


@pytest.mark.asyncio
async def test_resolver_tarefa_de_fundo_vai_para_geral_sem_classificar(orquestrador):
    form_data = {'messages': MENSAGEM_TEXTO, 'metadata': {'task': 'title_generation', 'task_body': {}}}
    assert await roteador.resolver(requisicao_falsa(['qwen3:14b']), 'chatdgs-auto', form_data) == 'qwen3:14b'
    orquestrador.assert_not_called()


@pytest.mark.asyncio
async def test_resolver_cai_para_geral_se_modelo_nao_existe(orquestrador, caplog):
    orquestrador.return_value = 'codigo'
    with caplog.at_level(logging.WARNING, logger=roteador.log.name):
        modelo = await roteador.resolver(requisicao_falsa(['qwen3:14b']), 'chatdgs-auto', {'messages': MENSAGEM_TEXTO})
    assert modelo == 'qwen3:14b'
    assert 'não está disponível' in caplog.text


@pytest.mark.asyncio
async def test_resolver_nunca_levanta_excecao(orquestrador):
    requisicao_quebrada = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))  # sem MODELS
    assert await roteador.resolver(requisicao_quebrada, 'chatdgs-auto', {'messages': MENSAGEM_TEXTO}) == 'qwen3:14b'


@pytest.mark.asyncio
async def test_log_nao_registra_conteudo_do_usuario(orquestrador, caplog):
    orquestrador.return_value = 'codigo'
    with caplog.at_level(logging.DEBUG, logger=roteador.log.name):
        await roteador.decidir(MENSAGEM_TEXTO)
    assert 'categoria=codigo modelo=qwen2.5-coder:14b classificacao_ms=' in caplog.text
    assert 'corrige' not in caplog.text


@pytest.mark.asyncio
async def test_modelos_virtuais_ligado(monkeypatch):
    registro = AsyncMock()
    monkeypatch.setattr(roteador, '_garantir_registro', registro)
    modelos = await roteador.modelos_virtuais()
    assert [m['id'] for m in modelos] == ['chatdgs-auto']
    assert modelos[0]['owned_by'] == 'router' and modelos[0]['info']['meta']['capabilities']['vision'] is True
    registro.assert_awaited_once()


def test_contexto_anterior_vai_para_o_orquestrador():
    mensagens = [
        {'role': 'system', 'content': 'instruções do sistema'},
        {'role': 'user', 'content': 'qual a regra de pagamento a clientes?'},
        {'role': 'assistant', 'content': 'Pagamos em 30 dias.'},
        {'role': 'user', 'content': 'e no caso de fornecedor?'},
    ]
    entrada = roteador.montar_entrada_orquestrador(mensagens)
    assert '[usuario] qual a regra de pagamento a clientes?' in entrada
    assert '[assistente] Pagamos em 30 dias.' in entrada
    assert '<ultima_mensagem>\ne no caso de fornecedor?\n</ultima_mensagem>' in entrada
    assert 'instruções do sistema' not in entrada


# --- Chamada HTTP (servidor local falso, não o Ollama real) -------------------


@pytest.mark.asyncio
async def test_chamada_http_desliga_thinking_e_temperatura_zero(monkeypatch):
    recebido = {}

    async def api_chat(request):
        recebido.update(await request.json())
        return web.json_response({'message': {'role': 'assistant', 'content': 'raciocinio'}})

    app = web.Application()
    app.router.add_post('/api/chat', api_chat)
    async with TestServer(app) as servidor:
        monkeypatch.setenv('CHATDGS_OLLAMA_URL', str(servidor.make_url('')).rstrip('/'))
        categoria, modelo = await roteador.decidir(MENSAGEM_TEXTO)

    assert (categoria, modelo) == ('raciocinio', 'gpt-oss:20b')
    assert recebido['model'] == 'qwen3:14b'
    assert recebido['think'] is False
    assert recebido['stream'] is False
    assert recebido['options']['temperature'] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('falha', ['timeout', 'http_404'])
async def test_falha_http_real_vira_geral(monkeypatch, caplog, falha):
    async def api_chat(request):
        if falha == 'timeout':
            await asyncio.sleep(2)
            return web.json_response({'message': {'content': 'codigo'}})
        return web.json_response({'error': "model 'qwen3:14b' not found"}, status=404)

    app = web.Application()
    app.router.add_post('/api/chat', api_chat)
    async with TestServer(app) as servidor:
        monkeypatch.setenv('CHATDGS_OLLAMA_URL', str(servidor.make_url('')).rstrip('/'))
        monkeypatch.setenv('CHATDGS_TIMEOUT', '0.2')
        with caplog.at_level(logging.ERROR, logger=roteador.log.name):
            categoria, _ = await roteador.decidir(MENSAGEM_TEXTO)

    assert categoria == 'geral'
    assert 'falha no orquestrador' in caplog.text
