"""Qwen3.8 chat defaults at the LocalAI -> Strata boundary."""
from struct import pack, unpack


DIRECT_PREFIX = '<think>\n\n</think>\n\n'
_MODELS = frozenset({
    'qwen3.8-flash-next-strata', 'Qwen3.8-Flash-Next-Deep',
    'qwen3.8-flash-next-strata-iq3xxs', 'qwen3.8-flash-next-strata-iq4xs',
    'qwen3.8-flash-next-strata-q4kxl',
})


def _float32(value):
    return unpack('f', pack('f', value))[0]


# Compare exact wire values, not rounded user overrides.
_INSTRUCT_T = (.7, _float32(.7))
_INSTRUCT_P = (.8, _float32(.8))


def thinking(cfg, options):
    """Return a bool for supported native chats, None for unrelated requests."""
    if cfg.get('model_name') not in _MODELS or cfg.get('tool_call_format') != 'native_xml':
        return None
    if not getattr(options, 'UseTokenizerTemplate', False) and not options.Prompt.rstrip('\n').endswith(
            '<|im_start|>assistant'):
        return None
    meta = options.Metadata
    if meta.get('enable_thinking') in ('true', 'false'):
        return meta['enable_thinking'] == 'true'
    return meta.get('reasoning_effort') != 'none'


def chat_prefix(cfg, options):
    """Use the official closed thinking block for an explicit direct answer."""
    return DIRECT_PREFIX if thinking(cfg, options) is False else '<think>\n'


def sampling(cfg, options):
    """Replace only inherited instruct defaults; never mutate the input proto."""
    temp, top_p, presence = options.Temperature, options.TopP, options.PresencePenalty
    # LocalAI has already merged the request and family values. A client
    # deliberately choosing those exact numbers can bypass the correction.
    if thinking(cfg, options) is True and options.Metadata.get('strata_sampling') != 'passthrough':
        temp = 1.0 if temp in _INSTRUCT_T else temp
        top_p = .95 if top_p in _INSTRUCT_P else top_p
        presence = 0.0 if presence == 1.5 else presence
    return temp, top_p, presence
