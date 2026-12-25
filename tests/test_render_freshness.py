from ambition_sfx_renderer import render


def test_sample_and_renderer_changes_invalidate_cached_audio(tmp_path, monkeypatch):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"first sample")
    cue = tmp_path / "test.sfx.yaml"
    cue.write_text("""schema: ambition.sfxir.v1
id: fixture.sample
duration_ms: 20
layers:
  - kind: sample
    path: sample.wav
""")
    initial = render.cue_hash(cue)
    sample.write_bytes(b"second sample")
    changed_sample = render.cue_hash(cue)
    assert initial != changed_sample
    monkeypatch.setattr(render, "renderer_fingerprint", lambda: "new renderer")
    assert render.cue_hash(cue) != changed_sample


CUE = """schema: ambition.sfxir.v1
id: fixture.tone
duration_ms: 20
layers:
  - {name: tone, kind: noise_burst, mode: burst, seed: 1, color: white, gain_db: -6, start_ms: 0, duration_ms: 10}
"""


def test_an_edit_during_a_render_leaves_the_output_stale(tmp_path, monkeypatch):
    cue = tmp_path / "fixture.tone.sfx.yaml"
    cue.write_text(CUE)
    rendered = render.render_layer

    def edited_meanwhile(*args, **kwargs):
        cue.write_text(CUE.replace("gain_db: -6", "gain_db: -12"))
        return rendered(*args, **kwargs)

    monkeypatch.setattr(render, "render_layer", edited_meanwhile)
    render.render_file(cue, out_root=tmp_path / "out")
    assert not render.is_render_current(cue, out_root=tmp_path / "out")[0]
    monkeypatch.setattr(render, "render_layer", rendered)
    render.render_file(cue, out_root=tmp_path / "out")
    assert render.is_render_current(cue, out_root=tmp_path / "out")[0]


def test_an_interrupted_write_keeps_the_whole_old_audio(tmp_path, monkeypatch):
    import pytest

    from ambition_sfx_renderer import io

    path = tmp_path / "a.wav"
    path.write_bytes(b"old")

    def cut(part, audio, sample_rate):
        part.write_bytes(b"ne")
        raise KeyboardInterrupt

    monkeypatch.setattr(io, "_write_audio", cut)
    with pytest.raises(KeyboardInterrupt):
        io.write_audio(path, None, 48000)
    assert path.read_bytes() == b"old" and list(tmp_path.iterdir()) == [path]
