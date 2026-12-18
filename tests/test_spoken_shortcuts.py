from fastcu.live.spoken_shortcuts import SpokenShortcuts
from fastcu.live.voice import normalize


def hyp(words):
    return [(word, 0.8) for word in words.split()]


def test_spoken_shortcut_waits_for_longest_phrase_and_does_not_rewrite_substrings():
    shortcuts = SpokenShortcuts({"jay": "Jay", "jay dot com": "jay.example", "shiv on": "Siobhan"}, normalize)
    assert shortcuts(hyp("open jay dot")) == hyp("open")
    assert shortcuts(hyp("open jay"), final=True) == hyp("open Jay")
    assert shortcuts(hyp("open jay dot com")) == hyp("open jay.example")
    assert shortcuts(hyp("message shiv on")) == hyp("message Siobhan")
    assert shortcuts(hyp("open jaybird")) == hyp("open jaybird")


def test_spoken_shortcuts_read_local_file_and_do_not_reexpand(tmp_path):
    path = tmp_path / "spoken-shortcuts.toml"
    assert SpokenShortcuts.load(path, normalize) is None
    path.write_text('[shortcuts]\n"my signoff" = "Thanks, Jay"\n"jay" = "Jason"\n')
    shortcuts = SpokenShortcuts.load(path, normalize)
    assert shortcuts(hyp("type my signoff")) == hyp("type Thanks, Jay")
