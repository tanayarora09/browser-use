from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import NotFoundError
from pydantic import BaseModel

from browser_use.llm.messages import UserMessage
from browser_use.llm.openrouter.chat import ChatOpenRouter


class StructuredResult(BaseModel):
	value: str = 'fallback'


@pytest.mark.asyncio
async def test_structured_output_uses_compatible_schema_and_provider_routing():
	chat = ChatOpenRouter(
		model='provider/model',
		api_key='test-key',
		extra_body={
			'provider': {'sort': 'latency'},
			'reasoning': {'effort': 'low'},
		},
	)
	create = AsyncMock(
		return_value=SimpleNamespace(
			usage=None,
			choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":"ok"}'))],
		)
	)
	chat._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

	result = await chat.ainvoke([UserMessage(content='test')], output_format=StructuredResult)

	assert result.completion == StructuredResult(value='ok')
	request = create.await_args.kwargs
	assert request['extra_body'] == {
		'provider': {'sort': 'latency', 'require_parameters': True},
		'reasoning': {'effort': 'low'},
	}
	schema = request['response_format']['json_schema']['schema']
	assert 'default' not in schema['properties']['value']


@pytest.mark.asyncio
async def test_plain_output_passes_extra_body_through_sdk_parameter():
	chat = ChatOpenRouter(
		model='provider/model',
		api_key='test-key',
		extra_body={'provider': {'require_parameters': False}},
	)
	create = AsyncMock(
		return_value=SimpleNamespace(
			usage=None,
			choices=[SimpleNamespace(message=SimpleNamespace(content='ok'))],
		)
	)
	chat._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

	result = await chat.ainvoke([UserMessage(content='test')])

	assert result.completion == 'ok'
	request = create.await_args.kwargs
	assert request['extra_body'] == {'provider': {'require_parameters': False}}
	assert 'provider' not in request


@pytest.mark.asyncio
async def test_structured_output_falls_back_to_json_object_for_unsupported_schema():
	chat = ChatOpenRouter(model='provider/model', api_key='test-key')
	request = httpx.Request('POST', 'https://openrouter.ai/api/v1/chat/completions')
	schema_error = NotFoundError(
		'No endpoints found that can handle the requested parameters',
		response=httpx.Response(404, request=request),
		body={'error': {'message': 'No endpoints found that can handle the requested parameters'}},
	)
	create = AsyncMock(
		side_effect=[
			schema_error,
			SimpleNamespace(
				usage=None,
				choices=[SimpleNamespace(message=SimpleNamespace(content='{"value":"ok"}'))],
			),
		]
	)
	chat._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

	result = await chat.ainvoke([UserMessage(content='test')], output_format=StructuredResult)

	assert result.completion == StructuredResult(value='ok')
	assert create.await_count == 2
	fallback_request = create.await_args_list[1].kwargs
	assert fallback_request['response_format'] == {'type': 'json_object'}
	assert 'JSON Schema' in fallback_request['messages'][-1]['content']
