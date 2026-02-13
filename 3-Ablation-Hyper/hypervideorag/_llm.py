import numpy as np
import torch
import asyncio
from sentence_transformers import SentenceTransformer
import requests
import aiohttp
from openai import AsyncOpenAI, AsyncAzureOpenAI, APIConnectionError, RateLimitError
from modelscope import AutoModel, AutoTokenizer, AutoModelForCausalLM, Qwen2_5_VLForConditionalGeneration, AutoProcessor
from faster_whisper import WhisperModel
from transformers import CLIPProcessor, CLIPModel
from ollama import AsyncClient
import ollama
from qwen_vl_utils import process_vision_info
from dataclasses import asdict, dataclass, field
import ast
import json
import time
import gc
import time
import logging
from functools import wraps
from typing import List, Tuple, Optional, Union, Callable, Any

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    retry_if_result
)
import os

from ._utils import compute_args_hash, wrap_embedding_func_with_attrs
from .base import BaseKVStorage
from ._utils import EmbeddingFunc

global_openai_async_client = None
global_azure_openai_async_client = None
global_vllm_gemma3_async_client=None
global_vllm_qwq_async_client=None
global_vllm_qwen3_32b_async_client=None
global_vllm_qwen3_8b_async_client=None
global_ollama_client = None

openai_api_key = "EMPTY"

def get_openai_async_client_instance():
    global global_openai_async_client
    if global_openai_async_client is None:
        global_openai_async_client = AsyncOpenAI()
    return global_openai_async_client

def get_azure_openai_async_client_instance():
    global global_azure_openai_async_client
    if global_azure_openai_async_client is None:
        global_azure_openai_async_client = AsyncAzureOpenAI()
    return global_azure_openai_async_client

def vllm_qwen3_8b_async_client_instance():
    global global_vllm_qwen3_8b_async_client
    if global_vllm_qwen3_8b_async_client is None:
        global_vllm_qwen3_8b_async_client = AsyncOpenAI(
        base_url="http://localhost:8001/v1",
        api_key=openai_api_key,
    )
    return global_vllm_qwen3_8b_async_client


def vllm_qwq_async_client_instance():
    global global_vllm_qwq_async_client
    if global_vllm_qwq_async_client is None:
        global_vllm_qwq_async_client = AsyncOpenAI(
        base_url="http://localhost:8004/v1",
        api_key=openai_api_key,
    )
    return global_vllm_qwq_async_client

# Setup LLM Configuration.
@dataclass
class LLMConfig:
    # To be set
    embedding_func_raw: callable
    embedding_model_name: str
    embedding_dim: int
    embedding_max_token_size: int
    embedding_batch_num: int    
    embedding_func_max_async: int 
    query_better_than_threshold: float
    
    best_model_func_raw: callable
    best_model_name: str    
    best_model_max_token_size: int
    best_model_max_async: int
    
    cheap_model_func_raw: callable
    cheap_model_name: str
    cheap_model_max_token_size: int
    cheap_model_max_async: int

    # Assigned in post init
    embedding_func: EmbeddingFunc  = None    
    best_model_func: callable = None    
    cheap_model_func: callable = None
    

    def __post_init__(self):
        embedding_wrapper = wrap_embedding_func_with_attrs(
            embedding_dim = self.embedding_dim,
            max_token_size = self.embedding_max_token_size,
            model_name = self.embedding_model_name)
        self.embedding_func = embedding_wrapper(self.embedding_func_raw)
        self.best_model_func = lambda prompt, *args, **kwargs: self.best_model_func_raw(
            self.best_model_name, prompt, *args, **kwargs
        )

        self.cheap_model_func = lambda prompt, *args, **kwargs: self.cheap_model_func_raw(
            self.cheap_model_name, prompt, *args, **kwargs
        )

##### longervideo configuration
@retry(
    stop=stop_after_attempt(15),  # Use the higher of the two attempt limits
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=(
        retry_if_exception_type((RateLimitError, APIConnectionError)) |
        retry_if_result(lambda result: result is None)
    )
)
async def vllm_complete_if_cache(
    model, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    if "qwen3-8b" in model:
        vllm_async_client = vllm_qwen3_8b_async_client_instance()
    else:
        print("Model recognize filed! Need to set new server")
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    # 移除 use_cache 参数，防止传递给 AsyncCompletions.create()
    if "use_cache" in kwargs:
        kwargs.pop("use_cache")
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(model, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None and if_cache_return["return"] is not None:
            return if_cache_return["return"]

    response = await vllm_async_client.chat.completions.create(
        model=model, messages=messages, **kwargs
    )
    
    if response.choices[0].message.reasoning_content:
        parse_response = response.choices[0].message.content
    elif response.choices[0].message.reasoning_content:
        parse_response = response.choices[0].message.reasoning_content
    else:
        parse_response = None

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": parse_response, "model": model}}
        )
        await hashing_kv.index_done_callback()
    return parse_response

async def vllm_openai_api_complete(
        model_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    try:
        # Your existing implementation
        result = await vllm_complete_if_cache(
            model_name,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            **kwargs,
        )
        if result is None:
            raise ValueError("LLM returned None - possible API issue")
        return result
    except Exception as e:
        print(f"LLM API Error: {e}")
        # Return a default/fallback response instead of None
        return "Error: LLM could not generate result."
    

@retry(
    stop=stop_after_attempt(15),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=(
        retry_if_exception_type((RateLimitError, APIConnectionError)) |
        retry_if_result(lambda result: result is None)
    )
)
async def vllm_embedding(model_name: str, texts: list[str]) -> np.ndarray:
    async def get_embedding(session, text: str):
        async with session.post(
            "http://localhost:8002/v1/embeddings",
            json={
                "model": model_name,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text}
                    ],
                }],
                "encoding_format": "float",
            },
        ) as response:
            response.raise_for_status()
            result = await response.json()
            return result["data"][0]["embedding"]

    async with aiohttp.ClientSession() as session:
        tasks = [get_embedding(session, text) for text in texts]
        embeddings = await asyncio.gather(*tasks)
    return np.array(embeddings)

longervideos_llm_config = LLMConfig(
    embedding_func_raw = vllm_embedding,
    embedding_model_name = "qwen3-embed-06b",
    embedding_dim = 1024,
    embedding_max_token_size  = 32000,
    embedding_batch_num = 32,
    embedding_func_max_async = 16,
    query_better_than_threshold = 0.2,

    # LLM        
    best_model_func_raw = vllm_openai_api_complete,
    best_model_name = "qwen3-8b",    
    best_model_max_token_size = 32768,
    best_model_max_async = 32,
        
    cheap_model_func_raw = vllm_openai_api_complete,
    cheap_model_name = "qwen3-8b",
    cheap_model_max_token_size = 32768,
    cheap_model_max_async = 32
)


######  Ollama configuration
def get_ollama_client_instance():
    global global_ollama_client
    if global_ollama_client is None:
        global_ollama_client = ollama
    return global_ollama_client

def ollama_minicpm_complete(model, prompt, images, options, max_retries=20, retry_delay=5) -> str:
    """
    Generate completion with Ollama API with retry logic.
    
    Args:
        model: The model to use
        prompt: The prompt text
        images: Images to include
        options: Generation options
        max_retries: Maximum number of retry attempts (default: 3)
        retry_delay: Delay between retries in seconds (default: 1)
    
    Returns:
        str: The generated response
        
    Raises:
        Exception: If all retry attempts fail
    """
    ollama_client = get_ollama_client_instance()
    
    for attempt in range(max_retries + 1):  # +1 to include the initial attempt
        try:
            # Send the request to Ollama
            response = ollama_client.generate(
                model=model,
                prompt=prompt,
                images=images,
                options=options
            )
            
            # Extract the response text
            response_text = response.get('response', '').strip() if response else None
            
            # Check for invalid responses
            if response_text is None or response_text == '' or '<no_answer>' in response_text:
                if attempt < max_retries:
                    logging.warning(f"Attempt {attempt + 1}: Invalid response (None, empty, or contains <no_answer>). Retrying...")
                    time.sleep(retry_delay)
                    continue
                else:
                    logging.error(f"All {max_retries + 1} attempts failed due to invalid responses")
                    raise Exception(f"Failed to get valid response after {max_retries + 1} attempts")
            
            # If we get here, we have a valid response
            return response_text
            
        except Exception as e:
            if attempt < max_retries:
                logging.warning(f"Attempt {attempt + 1}: API error occurred - {str(e)}. Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                continue
            else:
                logging.error(f"All {max_retries + 1} attempts failed due to API errors")
                raise Exception(f"Failed to complete request after {max_retries + 1} attempts. Last error: {str(e)}")
    
    # This should never be reached, but just in case
    raise Exception("Unexpected error in retry loop")

### VLLM bathc request
def vllm_multimedia_request(model, prompt, images):
    # For MiniCPM-V models, you typically need to include a special token like <image> in the prompt
    # to indicate where the image should be processed
    message = []
    for image in images:
        message.append({
            "prompt": prompt,  # Use the formatted prompt with image token
            "multi_modal_data": {"img": image},
        })
    print(message)
    outputs = model.generate(message)
    captions = []
    for o in outputs:
        text = o.outputs[0].text.strip().replace("\n", " ")
        captions.append(text)
    return captions


# def get_ollama_client_instance():
#     global global_ollama_client
#     if global_ollama_client is None:
#         global_ollama_client = ollama
#     return global_ollama_client

# def ollama_minicpm_complete(model, prompt, images, options) -> str:
#     ollama_client = get_ollama_client_instance()
#     # Send the request to Ollama
#     response = ollama_client.generate(
#         model=model,
#         prompt=prompt,
#         images=images,
#         options=options
#     )
#     return response['response'].strip()    

##### Reranker
def retry_on_error(max_retries: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """
    Decorator for retrying function calls on failure.
    
    Args:
        max_retries: Maximum number of retry attempts
        delay: Initial delay between retries in seconds
        backoff: Backoff multiplier for delay
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt == max_retries:
                        logging.error(f"Function {func.__name__} failed after {max_retries} retries: {e}")
                        raise e
                    
                    logging.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {e}. Retrying in {current_delay}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            raise last_exception
        return wrapper
    return decorator


import torch
import gc
import logging
from typing import List, Union, Optional, Tuple, Callable
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings

class QwenRerankerClient:
    """
    A client for the Qwen3-Reranker-8B model that loads the model once and provides
    reusable reranking functionality with retry capabilities and proper resource cleanup.
    """
    
    def __init__(self, model_name: str, 
                 use_flash_attention: bool = True,
                 torch_dtype = torch.float16,
                 max_length: int = 8192,
                 batch_size: int = 8,  # Add batch size control
                 retry_config: Optional[dict] = None):
        """
        Initialize the reranker client.
        
        Args:
            model_name: Name of the model to load
            use_flash_attention: Whether to use flash attention for better performance
            torch_dtype: Torch data type for the model
            max_length: Maximum sequence length
            batch_size: Maximum batch size for processing (reduce if OOM occurs)
            retry_config: Dictionary with retry configuration (max_retries, delay, backoff)
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.is_closed = False
        
        # Set up retry configuration
        default_retry_config = {"max_retries": 3, "delay": 1.0, "backoff": 2.0}
        self.retry_config = {**default_retry_config, **(retry_config or {})}
        
        # Configure logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Clear any existing CUDA cache before initialization
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        try:
            self._initialize_model(use_flash_attention, torch_dtype)
            self.logger.info(f"Reranker client initialized successfully with model: {model_name}")
        except Exception as e:
            self.logger.error(f"Failed to initialize reranker client: {e}")
            self.close()
            raise
    
    def _initialize_model(self, use_flash_attention: bool, torch_dtype):
        """Initialize the model and tokenizer."""
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, 
            padding_side='left', 
            trust_remote_code=True, 
            local_files_only=True
        )
        
        # Load model with memory-efficient settings
        model_kwargs = {
            'torch_dtype': torch_dtype,
            'local_files_only': True,
            'low_cpu_mem_usage': True,  # Use less CPU memory during loading
            'device_map': 'cuda:1'      # Directly load to GPU
        }
        
        if use_flash_attention:
            model_kwargs['attn_implementation'] = "flash_attention_2"
        
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, 
                **model_kwargs,
                trust_remote_code=True, 
                local_files_only=True
            ).eval()
        except Exception as e:
            self.logger.warning(f"Flash attention failed, falling back to standard attention: {e}")
            # Fallback without flash attention
            model_kwargs.pop('attn_implementation', None)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, 
                **model_kwargs,
                trust_remote_code=True, 
                local_files_only=True
            ).eval()
        
        # Enable gradient checkpointing to save memory during inference
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
        
        # Get token IDs for scoring
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        
        # Define prompt templates
        self.prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
    
    def close(self):
        """
        Properly close the client and free up resources.
        This method should be called when you're done using the client.
        """
        if self.is_closed:
            self.logger.warning("Client is already closed.")
            return
        
        try:
            # Move model to CPU and delete references
            if hasattr(self, 'model') and self.model is not None:
                self.model.cpu()
                del self.model
                self.model = None
            
            if hasattr(self, 'tokenizer'):
                del self.tokenizer
                self.tokenizer = None
            
            # Clear CUDA cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Force garbage collection
            gc.collect()
            
            self.is_closed = True
            self.logger.info("Reranker client closed and resources freed.")
            
        except Exception as e:
            self.logger.error(f"Error during client cleanup: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - automatically close the client."""
        self.close()
    
    def __del__(self):
        """Destructor - ensure resources are freed."""
        if not self.is_closed:
            self.close()
    
    def _check_if_closed(self):
        """Check if the client is closed and raise an error if it is."""
        if self.is_closed:
            raise RuntimeError("Client has been closed. Please create a new instance.")
    
    def format_instruction(self, instruction: Optional[str], query: str, doc: str) -> str:
        """
        Format the instruction, query, and document into the required format.
        
        Args:
            instruction: Task instruction (if None, uses default)
            query: The search query
            doc: The document to be ranked
            
        Returns:
            Formatted instruction string
        """
        self._check_if_closed()
        
        if instruction is None:
            instruction = 'Given a user query, retrieve relevant hyper graph entities or hyper edges that answer the query'
        
        return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction, query=query, doc=doc
        )
    
    def process_inputs_batch(self, pairs: List[str]) -> dict:
        """
        Process input pairs for the model with memory-efficient batching.
        
        Args:
            pairs: List of formatted instruction strings
            
        Returns:
            Processed inputs ready for the model
        """
        self._check_if_closed()
        
        try:
            # Tokenize with truncation to prevent extremely long sequences
            inputs = self.tokenizer(
                pairs, 
                padding=False, 
                truncation='longest_first',
                return_attention_mask=False, 
                max_length=min(self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens), 1024)  # Cap max length
            )
            
            # Add prefix and suffix tokens
            for i, ele in enumerate(inputs['input_ids']):
                inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
            
            # Pad sequences
            inputs = self.tokenizer.pad(
                inputs, 
                padding=True, 
                return_tensors="pt", 
                max_length=min(self.max_length, 1024)  # Cap max length
            )
            
            # Move to GPU
            for key in inputs:
                inputs[key] = inputs[key].to("cuda:1", non_blocking=True)
            
            return inputs
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                # Clear cache and retry with smaller batch
                torch.cuda.empty_cache()
                gc.collect()
                self.logger.warning("OOM during input processing, clearing cache and retrying")
                raise
            else:
                raise
    
    @torch.no_grad()
    def compute_logits_batch(self, inputs: dict) -> List[float]:
        """
        Compute relevance scores from model logits with memory management.
        
        Args:
            inputs: Processed model inputs
            
        Returns:
            List of relevance scores
        """
        self._check_if_closed()
        
        try:
            # Use autocast for memory efficiency
            with torch.cuda.amp.autocast(dtype=torch.float16):
                batch_scores = self.model(**inputs).logits[:, -1, :]
                
            # Move computation to CPU if needed to free GPU memory
            true_vector = batch_scores[:, self.token_true_id]
            false_vector = batch_scores[:, self.token_false_id]
            batch_scores = torch.stack([false_vector, true_vector], dim=1)
            batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
            scores = batch_scores[:, 1].exp().cpu().tolist()  # Move to CPU before converting to list
            
            # Clear intermediate tensors
            del batch_scores, true_vector, false_vector
            torch.cuda.empty_cache()
            
            return scores
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                # Clear cache and raise
                torch.cuda.empty_cache()
                gc.collect()
                self.logger.error("OOM during logits computation")
                raise
            else:
                raise
    
    def rerank(self, 
               queries: Union[str, List[str]], 
               documents: List[str],
               instruction: Optional[str] = None) -> List[float]:
        """
        Rerank documents based on their relevance to queries with memory-efficient batching.
        
        Args:
            queries: Single query string or list of queries (must match length of documents)
            documents: List of documents to be ranked
            instruction: Optional custom instruction (uses default if None)
            
        Returns:
            List of relevance scores for each query-document pair
        """
        self._check_if_closed()
        
        # Handle single query case
        if isinstance(queries, str):
            queries = [queries] * len(documents)
        
        if len(queries) != len(documents):
            raise ValueError("Number of queries must match number of documents")
        
        # Format instruction pairs
        pairs = [
            self.format_instruction(instruction, query, doc) 
            for query, doc in zip(queries, documents)
        ]
        
        # Process in batches to manage memory
        all_scores = []
        batch_size = min(self.batch_size, len(pairs))
        
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i + batch_size]
            
            try:
                # Process batch
                inputs = self.process_inputs_batch(batch_pairs)
                batch_scores = self.compute_logits_batch(inputs)
                all_scores.extend(batch_scores)
                
                # Clean up batch inputs
                del inputs
                torch.cuda.empty_cache()
                
            except RuntimeError as e:
                if "out of memory" in str(e) and batch_size > 1:
                    # Reduce batch size and retry
                    self.logger.warning(f"OOM with batch size {batch_size}, reducing to {batch_size // 2}")
                    torch.cuda.empty_cache()
                    gc.collect()
                    
                    # Process remaining items one by one
                    for j in range(i, min(i + batch_size, len(pairs))):
                        single_pair = [pairs[j]]
                        inputs = self.process_inputs_batch(single_pair)
                        batch_scores = self.compute_logits_batch(inputs)
                        all_scores.extend(batch_scores)
                        del inputs
                        torch.cuda.empty_cache()
                else:
                    raise
        
        return all_scores
    
    def rank_documents(self, 
                      query: str, 
                      documents: List[str],
                      instruction: Optional[str] = None) -> List[Tuple[int, str, float]]:
        """
        Rank documents by relevance to a single query and return sorted results.
        
        Args:
            query: The search query
            documents: List of documents to rank
            instruction: Optional custom instruction
            
        Returns:
            List of tuples (original_index, document, score) sorted by relevance score
        """
        self._check_if_closed()
        
        scores = self.rerank(query, documents, instruction)
        
        # Create list of (index, document, score) and sort by score
        ranked_docs = [(i, doc, score) for i, (doc, score) in enumerate(zip(documents, scores))]
        ranked_docs.sort(key=lambda x: x[2], reverse=True)
        
        return ranked_docs

##### OpenAI Configuration
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def openai_complete_if_cache(
    model, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    openai_async_client = get_openai_async_client_instance()
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(model, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        # NOTE: I update here to avoid the if_cache_return["return"] is None
        if if_cache_return is not None and if_cache_return["return"] is not None:
            return if_cache_return["return"]

    response = await openai_async_client.chat.completions.create(
        model=model, messages=messages, **kwargs
    )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": response.choices[0].message.content, "model": model}}
        )
        await hashing_kv.index_done_callback()
    return response.choices[0].message.content


async def gpt_4o_complete(
        model_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )

async def gpt_4o_mini_complete(
        model_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def openai_embedding(model_name: str, texts: list[str]) -> np.ndarray:
    openai_async_client = get_openai_async_client_instance()
    response = await openai_async_client.embeddings.create(
        model=model_name, input=texts, encoding_format="float"
    )
    return np.array([dp.embedding for dp in response.data])

openai_config = LLMConfig(
    embedding_func_raw = openai_embedding,
    embedding_model_name = "text-embedding-3-small",
    embedding_dim = 1536,
    embedding_max_token_size  = 8192,
    embedding_batch_num = 32,
    embedding_func_max_async = 16,
    query_better_than_threshold = 0.2,

    # LLM        
    best_model_func_raw = gpt_4o_complete,
    best_model_name = "gpt-4o",    
    best_model_max_token_size = 32768,
    best_model_max_async = 16,
        
    cheap_model_func_raw = gpt_4o_mini_complete,
    cheap_model_name = "gpt-4o-mini",
    cheap_model_max_token_size = 32768,
    cheap_model_max_async = 16
)

openai_4o_mini_config = LLMConfig(
    embedding_func_raw = openai_embedding,
    embedding_model_name = "text-embedding-3-small",
    embedding_dim = 1536,
    embedding_max_token_size  = 8192,
    embedding_batch_num = 32,
    embedding_func_max_async = 16,
    query_better_than_threshold = 0.2,

    # LLM        
    best_model_func_raw = gpt_4o_mini_complete,
    best_model_name = "gpt-4o-mini",    
    best_model_max_token_size = 32768,
    best_model_max_async = 16,
        
    cheap_model_func_raw = gpt_4o_mini_complete,
    cheap_model_name = "gpt-4o-mini",
    cheap_model_max_token_size = 32768,
    cheap_model_max_async = 16
)

###### Azure OpenAI Configuration
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def azure_openai_complete_if_cache(
    deployment_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    azure_openai_client = get_azure_openai_async_client_instance()
    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(deployment_name, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        # NOTE: I update here to avoid the if_cache_return["return"] is None
        if if_cache_return is not None and if_cache_return["return"] is not None:
            return if_cache_return["return"]

    response = await azure_openai_client.chat.completions.create(
        model=deployment_name, messages=messages, **kwargs
    )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {
                args_hash: {
                    "return": response.choices[0].message.content,
                    "model": deployment_name,
                }
            }
        )
        await hashing_kv.index_done_callback()
    return response.choices[0].message.content


async def azure_gpt_4o_complete(
        model_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await azure_openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )


async def azure_gpt_4o_mini_complete(
        model_name, prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await azure_openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        **kwargs,
    )



@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
)
async def azure_openai_embedding(model_name: str, texts: list[str]) -> np.ndarray:
    azure_openai_client = get_azure_openai_async_client_instance()
    response = await azure_openai_client.embeddings.create(
        model=model_name, input=texts, encoding_format="float"
    )
    return np.array([dp.embedding for dp in response.data])


azure_openai_config = LLMConfig(
    embedding_func_raw = azure_openai_embedding,
    embedding_model_name = "text-embedding-3-small",
    embedding_dim = 1536,
    embedding_max_token_size = 8192,    
    embedding_batch_num = 32,
    embedding_func_max_async = 16,
    query_better_than_threshold = 0.2,

    best_model_func_raw = azure_gpt_4o_complete,
    best_model_name = "gpt-4o",    
    best_model_max_token_size = 32768,
    best_model_max_async = 16,

    cheap_model_func_raw  = azure_gpt_4o_mini_complete,
    cheap_model_name = "gpt-4o-mini",
    cheap_model_max_token_size = 32768,
    cheap_model_max_async = 16
)



def qwen2_5vl_request(mode, model, message, json_parser=False, max_retries=3, retry_delay=1.0):
    generate_model = model[0]
    processor = model[1]
    
    for attempt in range(max_retries + 1):  # +1 to include the initial attempt
        try:
            if mode == "batch":
                text = processor.apply_chat_template(
                    message, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(message)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to("cuda:1")
                # Inference
                generated_ids = generate_model.generate(**inputs, max_new_tokens=8192)
                generated_ids_trimmed = [
                    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                caption = processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
                
            elif mode == 'single':
                texts = [
                    processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                    for msg in message
                ]
                
                # Process all messages to extract image and video inputs
                all_image_inputs = []
                all_video_inputs = []
                for msg in message:
                    image_inputs, video_inputs = process_vision_info(msg)
                    all_image_inputs.extend(image_inputs if image_inputs else [])
                    all_video_inputs.extend(video_inputs if video_inputs else [])
                
                inputs = processor(
                    text=texts,
                    images=all_image_inputs if all_image_inputs else None,
                    videos=all_video_inputs if all_video_inputs else None,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to("cuda:1")
                # Batch Inference
                generated_ids = generate_model.generate(**inputs, max_new_tokens=8192)
                generated_ids_trimmed = [
                    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                caption = processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]
            
            # Check if caption is None or empty
            if caption is None or caption.strip() == "":
                raise ValueError("Generated caption is None or empty")
            
            # Clean up caption
            caption = caption.replace("\n", "").replace("<|endoftext|>", "")
            
            if json_parser:
                try:
                    parsed_caption = json.loads(caption)
                    print(f"Successfully parsed JSON on attempt {attempt + 1}: {parsed_caption}")
                    return parsed_caption
                except json.JSONDecodeError as e:
                    print(f"JSON decode error on attempt {attempt + 1}: {e}")
                    if attempt == max_retries:
                        print(f"Max retries ({max_retries}) reached. Returning raw caption.")
                        return caption
                    print(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    continue
            else:
                print(f"Successfully generated caption on attempt {attempt + 1}")
                return caption
                
        except Exception as e:
            print(f"Error on attempt {attempt + 1}: {e}")
            if attempt == max_retries:
                print(f"Max retries ({max_retries}) reached. Raising exception.")
                raise e
            print(f"Retrying in {retry_delay} seconds...")
            time.sleep(retry_delay)
    
    # This should never be reached, but just in case
    return None

class CaptionModelManager:
    def __init__(self, model_path, device="cuda:1"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None

    def __enter__(self):
        print("Loading Caption model")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map=self.device,
            trust_remote_code=True,
            local_files_only=True
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True
        )
        return self.model, self.processor

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Cleaning up Caption model")
        if self.model is not None:
            del self.model
        if self.processor is not None:
            del self.processor
        torch.cuda.empty_cache()
        gc.collect()
        
class ASRModelManager:
    def __init__(self, model_path, device="cuda:1"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None
    
    def __enter__(self):
        print("Loading ASR model")
        # Clear any existing CUDA cache before loading
        torch.cuda.empty_cache()
        
        self.model = WhisperModel(self.model_path, device=self.device)
        self.model.logger.setLevel(logging.WARNING)
        return self.model
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Cleaning up ASR model")
        if self.model is not None:
            # Move model to CPU before deletion to free GPU memory
            if hasattr(self.model, 'cpu'):
                self.model.cpu()
            del self.model
            self.model = None
        
        # Force garbage collection and clear CUDA cache
        gc.collect()
        torch.cuda.empty_cache()
        
        # Additional cleanup - synchronize CUDA operations
        if torch.cuda.is_available():
            torch.cuda.synchronize()

class CLIPModelManager:
    def __init__(self, model_path, device="cuda:1"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None
    
    def __enter__(self):
        print("Loading CLIP model")
        # Clear any existing CUDA cache before loading
        torch.cuda.empty_cache()
        
        try:
            # Load model with explicit device placement and memory optimization
            self.model = CLIPModel.from_pretrained(
                self.model_path, 
                local_files_only=True,
                torch_dtype=torch.float16,  # Use half precision to save memory
                low_cpu_mem_usage=True      # Minimize CPU memory usage during loading
            ).to(self.device)
            
            self.processor = CLIPProcessor.from_pretrained(self.model_path, local_files_only=True)
            
            return self.model, self.processor
            
        except Exception as e:
            # Cleanup on failure
            self.__exit__(None, None, None)
            raise e
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Cleaning up CLIP model")
        
        # Move model to CPU first to free GPU memory
        if self.model is not None:
            self.model.cpu()
            del self.model
            self.model = None
        
        if self.processor is not None:
            del self.processor
            self.processor = None
        
        # Force garbage collection and clear CUDA cache
        gc.collect()
        torch.cuda.empty_cache()
        
        # Additional cleanup - synchronize CUDA operations
        if torch.cuda.is_available():
            torch.cuda.synchronize()