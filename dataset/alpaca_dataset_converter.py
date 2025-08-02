#!/usr/bin/env python3
import json
from jinja2 import Environment, BaseLoader

# --- Provided chat template ---
CHAT_TEMPLATE = r"""{%- if tools %}
<|im_start|>system
{%- if messages[0].role == 'system' %}{{ messages[0].content }}

{%- endif %}# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{%- for tool in tools %}    {{ tool | tojson }}
{%- endfor %}</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- set content = message.content if message.content is string else '' %}
    {%- if message.role == 'user' or (message.role == 'system' and not loop.first) %}
<|im_start|>{{ message.role }}
{{ content }}<|im_end|>
    {%- elif message.role == 'assistant' %}
<|im_start|>assistant
{{ content }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
<tool_call>
{"name": "{{ tool_call.name }}", "arguments": {{ tool_call.arguments | tojson }}}
</tool_call>
            {%- endfor %}
        {%- endif %}
<|im_end|>
    {%- elif message.role == 'tool' %}
<|im_start|>user
<tool_response>
{{ content }}
</tool_response><|im_end|>
    {%- endif %}
{%- endfor %}
"""


def render_chat(example):
    """
    Renders the conversation and tool definitions into the chat template.
    """
    env = Environment(loader=BaseLoader(), autoescape=False)
    tmpl = env.from_string(CHAT_TEMPLATE)
    return tmpl.render(
        tools=example['function'],
        messages=example['message'],
        add_generation_prompt=False
    )


def extract_training_example(example):
    """
    For each assistant tool call, generate one training example:
    - prompt includes conversation up to that call
    - completion is a single <tool_call> for that call
    """
    training_data = []
    messages = example['message']
    functions = example['function']

    for idx, msg in enumerate(messages):
        if msg['role'] == 'assistant':
            try:
                calls = json.loads(msg['content'])
            except json.JSONDecodeError:
                continue
            if not isinstance(calls, list):
                continue

            # Build prompt up to this assistant turn
            prompt_example = {
                'message': messages[:idx],
                'function': functions
            }
            prompt_text = render_chat(prompt_example)

            # One example per call
            for call in calls:
                call_str = json.dumps(call, separators=(',', ':'))
                completion = f"<tool_call>\n{call_str}\n</tool_call>"
                training_data.append({
                    'prompt': prompt_text,
                    'completion': completion
                })

    return training_data


def load_example_data(file_path):
    """
    Loads the example data from a JSON file.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def alpaca():
    examples = load_example_data('./data/fine_grained.json')
    print(f"Loaded {len(examples)} examples")

    all_trained = []
    for ex in examples:
        result = extract_training_example(ex)
        print(f"Extracted {len(result)} from example")
        all_trained.extend(result)

    out_file = 'dataset/alpaca.jsonl'
    with open(out_file, 'w', encoding='utf-8') as f:
        for item in all_trained:
            f.write(json.dumps(item) + '\n')
    print(f"Saved {len(all_trained)} training examples to {out_file}")

