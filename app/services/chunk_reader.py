"""OpenCV MP4 chunk frame reader (not yet implemented).

Will open finalized MP4 chunks from disk only (no RTSP connection),
yield frames lazily one by one with frame index and timestamp info,
handle corrupted files safely, and always release video captures.
"""
