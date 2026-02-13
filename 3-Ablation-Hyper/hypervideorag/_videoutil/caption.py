import os
import cv2
import torch
import numpy as np
import asyncio
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from moviepy.video.io.VideoFileClip import VideoFileClip
from .._llm import ollama_minicpm_complete, qwen2_5vl_request, CaptionModelManager
from .._utils import base64_encode_video
import base64
from io import BytesIO


def encode_video(video, frame_times):
    """
    Extract frames from video at specified times and convert to base64 strings.
    
    Args:
        video: MoviePy VideoFileClip object with get_frame method
        frame_times: List of time points to extract frames
        
    Returns:
        List of base64 encoded image strings
    """
    base64_images = []
    for t in frame_times:
        # Get frame from MoviePy (returns RGB numpy array)
        frame = video.get_frame(t)
        # Ensure frame is uint8
        frame = frame.astype('uint8')
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        # Encode frame as JPEG (keeping original resolution)
        success, encoded_img = cv2.imencode('.jpg', frame_bgr)
        if success:
            # Convert to base64
            img_str = base64.b64encode(encoded_img.tobytes()).decode('utf-8')
            base64_images.append(img_str)
    return base64_images

def segment_caption(video_name, video_path, segment_index2name, transcripts, segment_times_info, caption_result, error_queue):
    try:
        caption_model_path = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen2.5-VL-3B-Instruct"
        with CaptionModelManager(caption_model_path, "cuda:1") as (caption_model, caption_processor):
            with VideoFileClip(video_path) as video:
                for index in tqdm(segment_index2name, desc=f"Captioning Video {video_name}"):
                    frame_times = segment_times_info[index]["frame_times"]
                    # video_frames = encode_video(video, frame_times)
                    video_frames = base64_encode_video(video, frame_times)
                    segment_transcript = transcripts[index]
                    query = f"The transcript of the current video:\n{segment_transcript}.\nNow provide a description (caption) of the video in English."
                    params = {}
                    params["use_image_id"] = False
                    params["max_slice_nums"] = 2
                    content = []
                    for frame in video_frames:
                        # Format the base64 image properly for the model
                        content.append({"type": "image", "image": f"data:image;base64,{frame}"})
                    content.append({"type": "text", "text": query})
                    
                    message = [{
                        "role": "user",
                        "content": content,
                    }]
                    model = (caption_model, caption_processor)
                    segment_caption_text = qwen2_5vl_request('batch', model, message)
                    caption_result[index] = segment_caption_text.replace("\n", "").replace("<|endoftext|>", "")
                    # print("-----------------------------Insert Caption-----------------------------------------")
                    # print("segment transcript:\n", segment_transcript)
                    # print("generate caption:\n",segment_caption)
                    # print("-----------------------------------------------------------------------------------")
                    torch.cuda.empty_cache()
    except Exception as e:
        error_queue.put(f"Error in segment_caption:\n {str(e)}")
        raise RuntimeError

def merge_segment_information(segment_index2name, segment_times_info, transcripts, captions):
    inserting_segments = {}
    for index in segment_index2name:
        inserting_segments[index] = {"content": None, "time": None}
        segment_name = segment_index2name[index]
        inserting_segments[index]["time"] = '-'.join(segment_name.split('-')[-2:])
        inserting_segments[index]["content"] = f"Caption:\n{captions[index]}\nTranscript:\n{transcripts[index]}\n\n"
        inserting_segments[index]["transcript"] = transcripts[index]
        inserting_segments[index]["frame_times"] = segment_times_info[index]["frame_times"].tolist()
    return inserting_segments
        
def retrieved_segment_caption(caption_model, caption_tokenizer, refine_knowledge, retrieved_segments, video_path_db, video_segments, num_sampled_frames):
    caption_result = {}
    for this_segment in tqdm(retrieved_segments, desc='Captioning Segments for Given Query'):
        video_name = '_'.join(this_segment.split('_')[:-1])
        index = this_segment.split('_')[-1]
        video_path = video_path_db._data[video_name]
        timestamp = video_segments._data[video_name][index]["time"].split('-')
        start, end = eval(timestamp[0]), eval(timestamp[1])
        video = VideoFileClip(video_path)
        frame_times = np.linspace(start, end, num_sampled_frames, endpoint=False)
        video_frames = base64_encode_video(video, frame_times)
        segment_transcript = video_segments._data[video_name][index]["transcript"]
        # query = f"The transcript of the current video:\n{segment_transcript}.\nGiven a question: {query}, you have to extract relevant information from the video and transcript for answering the question."
        query = f"The transcript of the current video:\n{segment_transcript}.\nNow provide a very detailed description (caption) of the video in English and extract relevant information about: {refine_knowledge}'"
        params = {}
        params["use_image_id"] = False
        params["max_slice_nums"] = 2
        
        content = []
        for frame in video_frames:
            # Format the base64 image properly for the model
            content.append({"type": "image", "image": f"data:image;base64,{frame}"})
        content.append({"type": "text", "text": query})
        
        message = [{
            "role": "user",
            "content": content,
        }]
        segment_caption_text = qwen2_5vl_request('batch', (caption_model, caption_tokenizer), message)
        this_caption = segment_caption_text.replace("\n", "").replace("<|endoftext|>", "")
        caption_result[this_segment] = f"Caption:\n{this_caption}\nTranscript:\n{segment_transcript}\n\n"
        # 确保关闭视频文件
        if 'video' in locals() and video is not None:
            video.close()
        torch.cuda.empty_cache()
    return caption_result