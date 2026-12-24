"""app/voices.py: the voice table. Plain Python."""
import json

import pytest

from app.voices import parse, pick, read


def test_paths_resolve_from_the_file(tmp_path):
    f = tmp_path / 'voices.json'
    f.write_text(json.dumps({'a': {'lora': 'loras/a'}, 'b': {'prompt_wav': '/abs/b.wav', 'prompt_text': 'hello'}, 'c': {}}))
    v = read(str(f), ['ignored'])
    assert v['a'].lora == str(tmp_path / 'loras' / 'a')
    assert v['b'].prompt_wav == '/abs/b.wav' and v['b'].prompt_text == 'hello'
    assert v['c'].lora is None and v['c'].prompt_wav is None and v['c'].ref_wav is None


def test_no_file_means_plain_voices():
    v = read('', ['husein', 'idayu'])
    assert list(v) == ['husein', 'idayu'] and v['husein'].lora is None


@pytest.mark.parametrize('spec', [
    {'a': {'prompt_wav': 'x.wav'}},                 # a prompt clip without its words
    {'a': {'prompt_text': 'hello'}},                # words without a clip
    {'a': {'lora_path': 'x'}},                      # a misspelt key
    {'a': 'x'},
    ['a'],
])
def test_mistakes_are_refused(spec):
    with pytest.raises(ValueError):
        parse(spec)


def test_unknown_voice():
    v = parse({'main': {}, 'other': {}})
    assert pick(v, 'other', 'main').name == 'other'
    assert pick(v, 'nobody', 'main').name == 'main'
    with pytest.raises(KeyError):
        pick(v, 'nobody', 'main', unknown='error')
    with pytest.raises(KeyError):
        pick(v, 'nobody', 'missing-default')
