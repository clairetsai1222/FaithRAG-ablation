import asyncio
import html
import io
import csv
import json
import logging
import os
import re
import pdb
import numbers
from dataclasses import dataclass
from functools import wraps
from hashlib import md5
from typing import Any, Union, List
import xml.etree.ElementTree as ET
import cv2
import base64
import numpy as np
import tiktoken
from typing import Any, Union, List, Optional
from moviepy.video.io.VideoFileClip import VideoFileClip

tiktoken_cache_dir = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/tokenizer"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

assert os.path.exists(os.path.join(tiktoken_cache_dir, "9b5ad71b2ce5302211f9c61530b329a4922fc6a4")) 

ENCODER = None
logger = logging.getLogger("hyper-video-rag")
def set_logger(log_file: str):
    logger.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(file_handler)

# Utils types -----------------------------------------------------------------------
@dataclass
class EmbeddingFunc:
    embedding_dim: int
    max_token_size: int
    model_name: str
    func: callable

    async def __call__(self, *args, **kwargs) -> np.ndarray:
        # Had to fix this as the embedding function took only one named argument put it's passed in
        # positionally, now we need to pass both
        kwargs['model_name'] = self.model_name
        
        # If there are positional arguments, convert them to keyword arguments
        if args:
            # Assuming the first positional argument is always 'texts'
            if len(args) == 1 and isinstance(args[0], list):
                kwargs['texts'] = args[0]
            else:
                raise ValueError("Unexpected positional arguments. Expected a single list of texts")
        # Call the function with the updated keyword arguments
        return await self.func(**kwargs) 

def locate_json_string_body_from_string(content: str) -> Union[str, None]:
    """Locate the JSON string body from a string"""
    maybe_json_str = re.search(r"{.*}", content, re.DOTALL)
    if maybe_json_str is not None:
        return maybe_json_str.group(0)
    else:
        return None
    

def convert_response_to_json(response: str) -> dict:
    json_str = locate_json_string_body_from_string(response)
    assert json_str is not None, f"Unable to parse JSON from response: {response}"
    try:
        data = json.loads(json_str)
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON: {json_str}")
        raise e from None


def compute_args_hash(*args):
    return md5(str(args).encode()).hexdigest()


def compute_mdhash_id(content, prefix: str = ""):
    return prefix + md5(content.encode()).hexdigest()

# Decorators ------------------------------------------------------------------------
def limit_async_func_call(max_size: int, waitting_time: float = 0.0001):
    """Add restriction of maximum async calling times for a async func"""

    def final_decro(func):
        """Not using async.Semaphore to aovid use nest-asyncio"""
        __current_size = 0

        @wraps(func)
        async def wait_func(*args, **kwargs):
            nonlocal __current_size
            while __current_size >= max_size:
                await asyncio.sleep(waitting_time)
            __current_size += 1
            result = await func(*args, **kwargs)
            __current_size -= 1
            return result

        return wait_func

    return final_decro


def wrap_embedding_func_with_attrs(**kwargs):
    """Wrap a function with attributes"""

    def final_decro(func) -> EmbeddingFunc:
        new_func = EmbeddingFunc(**kwargs, func=func)
        return new_func

    return final_decro


def load_json(file_name):
    if not os.path.exists(file_name):
        return None
    with open(file_name, encoding="utf-8") as f:
        return json.load(f)
    

def write_json(json_obj, file_name):
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2, ensure_ascii=False)


def encode_string_by_tiktoken(content: str, model_name: str = "gpt-4o"):
    global ENCODER
    if ENCODER is None:
        ENCODER = tiktoken.get_encoding("cl100k_base") # ENCODER = tiktoken.encoding_for_model(model_name)
    tokens = ENCODER.encode(content)
    return tokens


def decode_tokens_by_tiktoken(tokens: list[int], model_name: str = "gpt-4o"):
    global ENCODER
    if ENCODER is None:
        ENCODER = tiktoken.get_encoding("cl100k_base") # ENCODER = tiktoken.encoding_for_model(model_name)
    content = ENCODER.decode(tokens)
    return content

# it's dirty to type, so it's a good way to have fun
def pack_user_ass_to_openai_messages(*args: str):
    roles = ["user", "assistant"]
    return [
        {"role": roles[i % 2], "content": content} for i, content in enumerate(args) #if content is not None
    ]


def split_string_by_multi_markers(content: str, markers: list[str]) -> list[str]:
    """Split a string by multiple markers"""
    if not markers:
        return [content]
    results = re.split("|".join(re.escape(marker) for marker in markers), content)
    return [r.strip() for r in results if r.strip()]

# -----------------------------------------------------------------------------------
# Refer the utils functions of the official GraphRAG implementation:
# https://github.com/microsoft/graphrag
def clean_str(input: Any) -> str:
    """Clean an input string by removing HTML escapes, control characters, and other unwanted characters."""
    # If we get non-string input, just give it back
    if not isinstance(input, str):
        return input

    result = html.unescape(input.strip())
    # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", result)


def is_float_regex(value):
    return bool(re.match(r"^[-+]?[0-9]*\.?[0-9]+$", value))


def truncate_list_by_token_size(list_data: list, key: callable, max_token_size: int):
    """Truncate a list of data by token size"""
    if max_token_size <= 0:
        return []
    tokens = 0
    for i, data in enumerate(list_data):
        tokens += len(encode_string_by_tiktoken(key(data)))
        if tokens > max_token_size:
            return list_data[:i]
    return list_data


def list_of_list_to_csv(data: list[list]) -> str:
    """Convert a list of lists to a CSV string with quoted fields and tab-separated values."""
    def enclose_string_with_quotes(content: Any) -> str:
        """Enclose a string with quotes, stripping existing quotes first."""
        if isinstance(content, (int, float)):
            return str(content)
        content = str(content).strip().strip("'").strip('"')
        return f'"{content}"'

    return "\n".join(
        ",\t".join(enclose_string_with_quotes(item) for item in row)
        for row in data
    )

# HyperRAGOnly
def csv_string_to_list(csv_string: str) -> List[List[str]]:
    output = io.StringIO(csv_string)
    reader = csv.reader(output)
    return [row for row in reader]

# HyperRAGOnly
def save_data_to_file(data, file_name):
    with open(file_name, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

# HyperRAGOnly
def xml_to_json(xml_file):
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Print the root element's tag and attributes to confirm the file has been correctly loaded
        print(f"Root element: {root.tag}")
        print(f"Root attributes: {root.attrib}")

        data = {"nodes": [], "edges": []}

        # Use namespace
        namespace = {"": "http://graphml.graphdrawing.org/xmlns"}

        for node in root.findall(".//node", namespace):
            node_data = {
                "id": node.get("id").strip('"'),
                "entity_type": node.find("./data[@key='d0']", namespace).text.strip('"')
                if node.find("./data[@key='d0']", namespace) is not None
                else "",
                "description": node.find("./data[@key='d1']", namespace).text
                if node.find("./data[@key='d1']", namespace) is not None
                else "",
                "source_id": node.find("./data[@key='d2']", namespace).text
                if node.find("./data[@key='d2']", namespace) is not None
                else "",
            }
            data["nodes"].append(node_data)

        for edge in root.findall(".//edge", namespace):
            edge_data = {
                "source": edge.get("source").strip('"'),
                "target": edge.get("target").strip('"'),
                "weight": float(edge.find("./data[@key='d3']", namespace).text)
                if edge.find("./data[@key='d3']", namespace) is not None
                else 0.0,
                "description": edge.find("./data[@key='d4']", namespace).text
                if edge.find("./data[@key='d4']", namespace) is not None
                else "",
                "keywords": edge.find("./data[@key='d5']", namespace).text
                if edge.find("./data[@key='d5']", namespace) is not None
                else "",
                "source_id": edge.find("./data[@key='d6']", namespace).text
                if edge.find("./data[@key='d6']", namespace) is not None
                else "",
            }
            data["edges"].append(edge_data)

        # Print the number of nodes and edges found
        print(f"Found {len(data['nodes'])} nodes and {len(data['edges'])} edges")

        return data
    except ET.ParseError as e:
        print(f"Error parsing XML file: {e}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None


def process_combine_contexts(hl, ll):
    header = None
    list_hl = csv_string_to_list(hl.strip())
    list_ll = csv_string_to_list(ll.strip())

    if list_hl:
        header = list_hl[0]
        list_hl = list_hl[1:]
    if list_ll:
        header = list_ll[0]
        list_ll = list_ll[1:]
    if header is None:
        return ""

    if list_hl:
        list_hl = [",".join(item[1:]) for item in list_hl if item]
    if list_ll:
        list_ll = [",".join(item[1:]) for item in list_ll if item]

    combined_sources_set = set(filter(None, list_hl + list_ll))

    combined_sources = [",\t".join(header)]

    for i, item in enumerate(combined_sources_set, start=1):
        combined_sources.append(f"{i},\t{item}")

    combined_sources = "\n".join(combined_sources)

    return combined_sources


# def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
#     try:
#         # If there is already an event loop, use it.
#         loop = asyncio.get_event_loop()
#     except RuntimeError:
#         # If in a sub-thread, create a new event loop.
#         logger.info("Creating a new event loop in a sub-thread.")
#         loop = asyncio.new_event_loop()
#         asyncio.set_event_loop(loop)
#     return loop

def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    """
    Ensure that there is always an event loop available.

    This function tries to get the current event loop. If the current event loop is closed or does not exist,
    it creates a new event loop and sets it as the current event loop.

    Returns:
        asyncio.AbstractEventLoop: The current or newly created event loop.
    """
    try:
        # Try to get the current event loop
        current_loop = asyncio.get_event_loop()
        if current_loop.is_closed():
            raise RuntimeError("Event loop is closed.")
        return current_loop

    except RuntimeError:
        # If no event loop exists or it is closed, create a new one
        logger.info("Creating a new event loop in main thread.")
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        return new_loop


def exec_merge_lists(list1, list2, key_columns=None):
    """
    Merge two lists and remove duplicates.
    
    Args:
        list1: First list to merge
        list2: Second list to merge  
        key_columns: List of column indices to use for duplicate detection.
                    If None, uses entire row for comparison.
                    
    Returns:
        Merged list with duplicates removed
    """
    # Start with first list
    merged = list1.copy()
    
    if key_columns is None:
        # Use entire row for comparison
        existing_rows = set()
        for row in list1:
            # Convert lists to tuples, keep strings and other types as-is
            if isinstance(row, list):
                row_key = tuple(row)
            else:
                row_key = row
            existing_rows.add(row_key)
        
        for row in list2:
            # Convert lists to tuples, keep strings and other types as-is
            if isinstance(row, list):
                row_key = tuple(row)
                # Convert the actual row for storage
                converted_row = tuple(row)
            else:
                row_key = row
                converted_row = row
            if row_key not in existing_rows:
                merged.append(converted_row)
                existing_rows.add(row_key)
    else:
        # Use specific columns for duplicate detection
        existing_keys = set()
        
        # Process list1 and convert lists to tuples in key columns
        for idx, row in enumerate(list1):
            key_parts = []
            # Create a copy of the row for potential modification
            new_row = list(row) if hasattr(row, '__iter__') and not isinstance(row, str) else row
            
            for i in key_columns:
                if i < len(row):
                    value = row[i]
                    # Convert lists to tuples, keep strings and other types as-is
                    if isinstance(value, list):
                        converted_value = tuple(value)
                        key_parts.append(converted_value)
                        # Update the row with the converted value
                        if hasattr(new_row, '__setitem__'):
                            new_row[i] = converted_value
                    else:
                        key_parts.append(value)
            key = tuple(key_parts)
            existing_keys.add(key)
            # Update the merged list with the converted row
            merged[idx] = new_row
        
        for row in list2:
            # Create a copy of the row for potential modification
            new_row = list(row) if hasattr(row, '__iter__') and not isinstance(row, str) else row
            
            key_parts = []
            for i in key_columns:
                if i < len(row):
                    value = row[i]
                    # Convert lists to tuples, keep strings and other types as-is
                    if isinstance(value, list):
                        converted_value = tuple(value)
                        key_parts.append(converted_value)
                        # Update the row with the converted value
                        if hasattr(new_row, '__setitem__'):
                            new_row[i] = converted_value
                    else:
                        key_parts.append(value)
            key = tuple(key_parts)
            if key not in existing_keys:
                merged.append(new_row)
                existing_keys.add(key)
    
    return merged


def rerank_merge_columns(data, columns):
    """
    Merge specified columns from each row into comma-separated strings.
    
    Args:
        data: List of lists where first row contains headers
        columns: List of column names to merge
    
    Returns:
        List of merged strings (excluding header row)
    """
    if not data or len(data) < 2:
        return []
    
    headers = data[0]
    col_indices = [headers.index(col) for col in columns if col in headers]
    
    return [','.join(str(row[i]) for i in col_indices) for row in data[1:]]

def add_rerank_column(combined_relationships, rerank_scores, column_name):
    """
    Add a 'rerank' column to the combined_relationships table.
    
    Args:
        combined_relationships: List of lists representing the table
        rerank_scores: List of rerank scores where index corresponds to the 'id' column
    
    Returns:
        Modified table with the new 'rerank' column
    """
    # Make a copy to avoid modifying the original table
    result = [row[:] for row in combined_relationships]
    
    # Add 'rerank' to the header row
    result[0].append(column_name)
    
    # Add rerank scores to data rows
    for i in range(1, len(result)):
        row_id = result[i][0]  # Get the id from the first column
        rerank_score = rerank_scores[row_id]  # Get corresponding score
        result[i].append(rerank_score)
    
    return result

def column_extract_and_calculate_max(combined_relationships, column_name):
    # Get the index of the specified column
    header = combined_relationships[0]
    if column_name not in header:
        raise ValueError(f"Column '{column_name}' not found in the header.")
    
    column_index = header.index(column_name)
    
    # Extract the column data
    column_data = [row[column_index] for row in combined_relationships[1:]]
    
    # Calculate the maximum value
    if all(isinstance(item, numbers.Number) for item in column_data):
        # 计算提取列数据中的最大值
        max_value = max(column_data)
    else:
        max_value = None
    return column_data, max_value

def reorder_table_by_column(table, sort_column, topk_chunks, descending=True):
    """
    Reorders table samples by a specified column, updates IDs, and returns top K samples.
    
    Args:
        table (list): List of lists where first row is header, subsequent rows are data
        sort_column (str): Name of the column to sort by
        topk_chunks (int): Number of top samples to return
        descending (bool): If True, sort in descending order; if False, ascending order
    
    Returns:
        list: Reordered table with updated IDs and top K samples
    
    Raises:
        ValueError: If sort_column is not found in header or table is empty
        IndexError: If topk_chunks is larger than available data rows
    """
    
    # Validate input
    if not table or len(table) < 2:
        raise ValueError("Table must have at least a header row and one data row")
    
    # Extract header and data rows
    header = table[0]
    data_rows = table[1:]
    
    # Find the index of the sort column
    try:
        sort_column_index = header.index(sort_column)
    except ValueError:
        raise ValueError(f"Column '{sort_column}' not found in header: {header}")
    
    # Find the index of the 'id' column (assuming it exists)
    try:
        id_column_index = header.index("id")
    except ValueError:
        raise ValueError("'id' column not found in header")
    
    # Sort data rows by the specified column
    # Handle both numeric and string values
    def sort_key(row):
        value = row[sort_column_index]
        # Try to convert to float for numeric sorting, fallback to string
        try:
            return float(value)
        except (ValueError, TypeError):
            return str(value)
    
    sorted_data = sorted(data_rows, key=sort_key, reverse=descending)
    
    # Validate topk_chunks
    if topk_chunks > len(sorted_data):
        raise IndexError(f"topk_chunks ({topk_chunks}) cannot be larger than number of data rows ({len(sorted_data)})")
    
    # Take top K samples
    top_samples = sorted_data[:topk_chunks]
    
    # Update IDs starting from 0
    for i, row in enumerate(top_samples):
        row[id_column_index] = i
    
    # Return table with header and top K samples
    return [header] + top_samples

def remove_webm_with_mp4_equivalent(video_files):
    """
    Remove .webm files from video_files list if there's a corresponding .mp4 file
    with the same base filename.
    
    Args:
        video_files (list): List of video filenames
        
    Returns:
        list: Filtered list with .webm files removed where .mp4 equivalent exists
    """
    # Get all .mp4 base names (without extension)
    mp4_base_names = set()
    for file in video_files:
        if file.endswith('.mp4'):
            base_name = file[:-4]  # Remove .mp4 extension
            mp4_base_names.add(base_name)
    
    # Filter out .webm files that have corresponding .mp4 files
    filtered_files = []
    for file in video_files:
        if file.endswith('.webm'):
            base_name = file[:-5]  # Remove .webm extension
            if base_name not in mp4_base_names:
                filtered_files.append(file)
        else:
            filtered_files.append(file)
    
    return filtered_files

async def check_token_length(tokenizer, input_text, max_token, prompt_format, prompt_content, use_llm_func):
    tokens = tokenizer.tokenize(input_text)
    # Get the number of tokens
    num_tokens = len(tokens)
    # Check if the number of tokens exceeds 32768
    if num_tokens > max_token:
        video_prompt = f"""
        Condense and summarize the following text while retaining as much key information as possible, keeping all key details and maintaining the original format and structure.
        Only output the content of the modified text, without other text.
        
        Text:
        
        "{prompt_content[0]}"
        """
        text_prompt = f"""
        Condense and summarize the following text while retaining as much key information as possible, keeping all key details and maintaining the original format and structure.
        Only output the content of the modified text, without other text.
        
        Text:
        
        "{prompt_content[1]}"
        """
        video_condenses = await use_llm_func(video_prompt,)
        chunk_condensed = await use_llm_func(text_prompt)
        sys_prompt = prompt_format.format(
            video_data=video_condenses,
            chunk_data=chunk_condensed,
            response_type=prompt_content[2]
        )
        return sys_prompt
    else:
        return input_text

def base64_encode_video(
    video: Optional[VideoFileClip] = None,
    frame_times: Optional[List[float]] = None,
    imgs: Optional[np.ndarray] = None
):
    """
    Extract frames from video at specified times and convert to base64 strings.
    
    Args:
        video: MoviePy VideoFileClip object with get_frame method
        frame_times: List of time points to extract frames
        img: Single image array (RGB numpy array)
        
    Returns:
        List of base64 encoded image strings (without data:image/jpeg;base64, prefix)
    """
    base64_images = []
    
    # Process video frames
    if video is not None and frame_times is not None:
        for t in frame_times:
            try:
                # Get frame from MoviePy (returns RGB numpy array)
                frame = video.get_frame(t)
                # Ensure frame is uint8
                frame = frame.astype('uint8')
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                # Encode frame as JPEG (keeping original resolution)
                success, encoded_img = cv2.imencode('.jpg', frame_bgr)
                if success:
                    # Convert to base64 (without data URL prefix)
                    img_str = base64.b64encode(encoded_img.tobytes()).decode('utf-8')
                    base64_images.append(img_str)
                else:
                    print(f"[Warning] Failed to encode frame at time {t}")
            except Exception as e:
                print(f"[Warning] Failed to process frame at time {t}: {e}")
                continue
    
    # Process single image
    if imgs is not None:
        try:
            base64_images = []
            for img in imgs:
                frame = img.astype('uint8')
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                success, encoded_img = cv2.imencode('.jpg', frame_bgr)
                if success:
                    # Convert to base64 (without data URL prefix)
                    img_str = base64.b64encode(encoded_img.tobytes()).decode('utf-8')
                    base64_images.append(img_str)
                else:
                    print("[Warning] Failed to encode single image")
        except Exception as e:
            print(f"[Warning] Failed to process single image: {e}")
    
    return base64_images


