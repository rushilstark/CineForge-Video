import librosa
import numpy as np

def test_agglomerative():
    # create dummy mfcc_sync
    mfcc_sync = np.random.rand(13, 20)
    bounds = librosa.segment.agglomerative(mfcc_sync, 4)
    print("bounds:", bounds)
    print("type:", type(bounds))
    print("shape:", bounds.shape if hasattr(bounds, 'shape') else len(bounds))
    
if __name__ == "__main__":
    test_agglomerative()
