import sys
import os
import shutil

# Make dummy movie and music
os.makedirs('test_data', exist_ok=True)
os.system('ffmpeg -f lavfi -i testsrc=duration=5:size=320x240:rate=10 -c:v libx264 -y test_data/test_movie.mp4 >/dev/null 2>&1')
os.system('ffmpeg -f lavfi -i sine=frequency=440:duration=5 -c:a aac -y test_data/test_music.m4a >/dev/null 2>&1')

import app
class DummyProgress:
    def __call__(self, pct, desc=''):
        print(f'{desc} {pct}')

try:
    print('Testing phase 1...')
    res = app.phase_1_analyze(
        movie_path='test_data/test_movie.mp4',
        reference_path=None,
        char_photo_path=None,
        prompt='test prompt',
        music_source='Upload my own MP3',
        custom_music_path='test_data/test_music.m4a',
        gr_progress=DummyProgress()
    )
    if res[0] is None:
        print('Error:', res[4])
        sys.exit(1)
        
    state = res[0]
    
    print('Testing style generation...')
    from core.beat_analyzer import BeatGrid
    # Phase 2 assemble for style path
    style_videos = app.generate_style_edits(state, DummyProgress())
    print('Success!', list(style_videos.keys()))
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
