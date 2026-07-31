import sys
import os
import glob
from moviepy import VideoFileClip, concatenate_videoclips, AudioFileClip

def recover():
    fx_paths = sorted(glob.glob("/Users/rushilreddy/cineforge/cineforge_work/session_1784209012/output/fx/fx_*.mp4"))
    clips = [VideoFileClip(p) for p in fx_paths]

    target_res = clips[0].size
    for i, c in enumerate(clips):
        if c.size != target_res:
            clips[i] = c.resize(newsize=target_res)

    video = concatenate_videoclips(clips, method="compose")
    
    try:
        music = AudioFileClip("/Users/rushilreddy/cineforge/cineforge_work/session_1784209012/ref_audio.wav")
        music = music.subclip(0, video.duration)
        music = music.audio_fadeout(1.5)
        video = video.set_audio(music)
    except Exception as e:
        print("Music mix failed, continuing without audio:", e)

    out_path = "/Users/rushilreddy/cineforge/cineforge_work/session_1784209012/output/edit.mp4"
    video.write_videofile(out_path, fps=24, codec="libx264", audio_codec="aac", preset="fast", threads=4)
    print(f"Recovered edit saved to {out_path}")

if __name__ == "__main__":
    recover()
