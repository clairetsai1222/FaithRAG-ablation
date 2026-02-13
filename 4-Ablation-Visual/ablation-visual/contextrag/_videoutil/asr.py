import os
import torch
import logging
from tqdm import tqdm
from faster_whisper import WhisperModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

def speech_to_text(video_name, working_dir, segment_index2name, audio_output_format):
    model = WhisperModel(f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/faster-distil-whisper-large-v3", use_fast=True, device='cuda', device_index=0)
    model.logger.setLevel(logging.WARNING)
    
    cache_path = os.path.join(working_dir, '_cache', video_name)
    
    transcripts = {}
    for index in tqdm(segment_index2name, desc=f"Speech Recognition {video_name}"):
        segment_name = segment_index2name[index]
        audio_file = os.path.join(cache_path, f"{segment_name}.{audio_output_format}")
        segments, info = model.transcribe(audio_file)
        result = ""
        for segment in segments:
            cleaned_text = segment.text.replace("I don't know", "").replace('I don\'t know', "")
            # print(cleaned_text)
            result += "[%.2fs -> %.2fs] %s\n" % (segment.start, segment.end, cleaned_text)
        transcripts[index] = result
    
    return transcripts