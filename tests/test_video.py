from supermimic_mlx.video import h264_args

X264, OPEN = " V....D libx264    H.264 (codec h264)\n", " V....D libopenh264    OpenH264 (codec h264)\n"


def test_encoder_choice():
    assert h264_args(26, X264 + OPEN) == ["-vcodec", "libx264", "-crf", "26"]
    assert h264_args(None, X264) == ["-vcodec", "libx264"]
    assert h264_args(26, OPEN)[:2] == ["-vcodec", "libopenh264"]
