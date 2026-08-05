import os
import subprocess
import tempfile
import wave

import av
import torch


def _write_video(video, path, fps):
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=int(fps))
    stream.width, stream.height = video[0].size
    stream.pix_fmt = "yuv420p"
    for image in video:
        for packet in stream.encode(av.VideoFrame.from_image(image)):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def write_video_audio(video, audio, output_path, fps=24, audio_sample_rate=32000):
    """Mux PIL video frames and a [channels, samples] float tensor into MP4."""
    if not video:
        raise ValueError("video must contain at least one frame")
    output_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=output_dir, delete=False) as video_tmp:
        video_path = video_tmp.name
    _write_video(video, video_path, fps)
    if audio is None:
        os.replace(video_path, output_path)
        return

    samples = audio.detach().float().cpu()
    if samples.ndim == 1:
        samples = samples.unsqueeze(0)
    if samples.shape[0] == 1:
        samples = samples.repeat(2, 1)
    elif samples.shape[0] > 2:
        samples = samples[:2]
    pcm = (samples.clamp(-1, 1) * 32767).to(torch.int16).T.contiguous().numpy()
    with tempfile.NamedTemporaryFile(suffix=".wav", dir=output_dir, delete=False) as audio_tmp:
        audio_path = audio_tmp.name
    try:
        with wave.open(audio_path, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(int(audio_sample_rate))
            wav.writeframes(pcm.tobytes())
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-i", audio_path,
             "-c:v", "copy", "-c:a", "aac", "-shortest", output_path],
            check=True,
        )
    finally:
        for path in (video_path, audio_path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
