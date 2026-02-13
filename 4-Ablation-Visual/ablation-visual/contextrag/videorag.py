import os
import sys
import json
import shutil
import asyncio
import gc
import multiprocessing
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import Callable, Dict, List, Optional, Type, Union, cast
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from transformers import AutoModel, AutoTokenizer
import tiktoken
import torch


from ._llm import (
    LLMConfig,
    longervideos_llm_config,
    CaptionModelManager,
    ASRModelManager,
    CLIPModelManager,
)

from ._op import (
    chunking_by_video_segments,
    extract_entities,
    get_chunks,
    contextrag_query,
)
from ._storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    NanoVectorDBVideoSegmentStorage,
    NetworkXStorage,
)
from ._utils import (
    limit_async_func_call,
    wrap_embedding_func_with_attrs,
    convert_response_to_json,
    always_get_an_event_loop,
    logger,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    StorageNameSpace,
    QueryParam,
)
from ._videoutil import(
    split_video,
    segment_caption,
    merge_segment_information,
    keyframe_extraction,
    saving_all_segments,
)

tiktoken_cache_dir = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/tokenizer"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

assert os.path.exists(os.path.join(tiktoken_cache_dir, "9b5ad71b2ce5302211f9c61530b329a4922fc6a4")) 

@dataclass
class VideoRAG:
    working_dir: str = field(
        default_factory=lambda: f"./videorag_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )
    
    # video
    threads_for_split: int = 10
    video_segment_length: int = 30 # seconds
    rough_num_frames_per_segment: int = 5 # frames
    fine_num_frames_per_segment: int = 15 # frames
    video_output_format: str = "mp4"
    audio_output_format: str = "mp3"
    frame_output_format: str = "jpg"
    video_embedding_batch_num: int = 2
    segment_retrieval_top_k: int = 4
    video_embedding_dim: int = 1024
    
    # query
    retrieval_topk_chunks: int = 2
    query_better_than_threshold: float = 0.2
    
    # graph mode
    enable_local: bool = True
    enable_naive_rag: bool = True

    # text chunking
    chunk_func: Callable[
        [
            list[list[int]],
            List[str],
            tiktoken.Encoding,
            Optional[int],
        ],
        List[Dict[str, Union[str, int]]],
    ] = chunking_by_video_segments
    chunk_token_size: int = 1200
    # chunk_overlap_token_size: int = 100
    tiktoken_model_name: str = "cl100k_base"

    # entity extraction
    entity_extract_max_gleaning: int = 1
    entity_summary_to_max_tokens: int = 500

    # Change to your LLM provider
    llm: LLMConfig = field(default_factory=longervideos_llm_config)
    
    # entity extraction
    entity_extraction_func: callable = extract_entities
    
    # storage
    key_string_value_json_storage_cls: Type[BaseKVStorage] = JsonKVStorage
    vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBStorage
    vs_vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBVideoSegmentStorage
    vector_db_storage_cls_kwargs: dict = field(default_factory=dict)
    graph_storage_cls: Type[BaseGraphStorage] = NetworkXStorage
    enable_llm_cache: bool = True

    # extension
    always_create_working_dir: bool = True
    addon_params: dict = field(default_factory=dict)
    convert_response_to_json_func: callable = convert_response_to_json       
    
    def __post_init__(self):
        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self).items()])
        logger.debug(f"VideoRAG init with param:\n\n  {_print_config}\n")
        
        if not os.path.exists(self.working_dir) and self.always_create_working_dir:
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        self.video_path_db = self.key_string_value_json_storage_cls(
            namespace="video_path", global_config=asdict(self)
        )
        
        self.video_segments = self.key_string_value_json_storage_cls(
            namespace="video_segments", global_config=asdict(self)
        )

        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks", global_config=asdict(self)
        )

        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache", global_config=asdict(self)
            )
            if self.enable_llm_cache
            else None
        )

        self.chunk_entity_relation_graph = self.graph_storage_cls(
            namespace="chunk_entity_relation", global_config=asdict(self)
        )

        self.embedding_func = limit_async_func_call(self.llm.embedding_func_max_async)(wrap_embedding_func_with_attrs(
                embedding_dim = self.llm.embedding_dim,
                max_token_size = self.llm.embedding_max_token_size,
                model_name = self.llm.embedding_model_name)(self.llm.embedding_func))
        self.entities_vdb = (
            self.vector_db_storage_cls(
                namespace="entities",
                global_config=asdict(self),
                embedding_func=self.embedding_func,
                meta_fields={"entity_name"},
            )
            if self.enable_local
            else None
        )
        self.chunks_vdb = (
            self.vector_db_storage_cls(
                namespace="chunks",
                global_config=asdict(self),
                embedding_func=self.embedding_func,
            )
            if self.enable_naive_rag
            else None
        )
        
        self.video_segment_feature_vdb = (
            self.vs_vector_db_storage_cls(
                namespace="video_segment_feature",
                global_config=asdict(self),
                embedding_func=None, # we code the embedding process inside the insert() function.
            )
        )
        
        self.llm.best_model_func = limit_async_func_call(self.llm.best_model_max_async)(
            partial(self.llm.best_model_func, hashing_kv=self.llm_response_cache)
        )
        self.llm.cheap_model_func = limit_async_func_call(self.llm.cheap_model_max_async)(
            partial(self.llm.cheap_model_func, hashing_kv=self.llm_response_cache)
        )
        
        self.community_reports = self.key_string_value_json_storage_cls(
            namespace="community_reports", global_config=asdict(self)
        )
        
        self.caption_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen2.5-VL-3B-Instruct",
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="cuda:0",
                trust_remote_code=True,
                local_files_only=True
            ).to("cuda:0")
        self.caption_tokenizer = AutoProcessor.from_pretrained(f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen2.5-VL-3B-Instruct", trust_remote_code=True, local_files_only=True)
        if hasattr(self.caption_tokenizer, "save_pretrained"):
            self.caption_tokenizer.save_pretrained(f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen2.5-VL-3B-Instruct")
        
    def insert_video(self, video_path_list=None):
        loop = always_get_an_event_loop()

        for video_path in video_path_list:
            # ---------------------Step0: check the existence-----------------------
            video_name = os.path.basename(video_path).split('.')[0]
            if video_name in self.video_segments._data:
                logger.info(f"Find the video named {os.path.basename(video_path)} in storage and skip it.")
                continue
            loop.run_until_complete(self.video_path_db.upsert(
                {video_name: video_path}
            ))
            # ---------------------Step1: split the videos TO about 30s segments--------------------
            logger.info('split video with scene detect and audio transcript')
            asr_model_path = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/faster-distil-whisper-large-v3"
            with ASRModelManager(asr_model_path, "cuda:0") as (asr_model):
                segment_index2name, segment_times_info = split_video(
                    asr_model=asr_model,
                    video_path=video_path, 
                    working_dir=self.working_dir, 
                    threshold=30.0,
                )
            print('----------------------------------------------------------------------------------------------------------------------------------------')
            # ---------------Step3: choose frame with improved K-means----------------
            clip_model_path = f'/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/openai-clip-vit-large-patch14'
            with CLIPModelManager(clip_model_path, "cuda:0") as (clip_model, clip_processor):
                segment_times_info = keyframe_extraction(clip_model, clip_processor, segment_times_info, video_path, min_keyframes=5, max_keyframes=35)
                
            print('----------------------------------------------------------------------------------------------------------------------------------------')
            # ---------------Step3: obtain caption of the video clip--------------
            logger.info('Obtain video clip caption')
            caption_model_path = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen2.5-VL-3B-Instruct"
            with CaptionModelManager(caption_model_path, "cuda:0") as (caption_model, caption_processor):
                segment_times_info = segment_caption('batch', video_name, video_path, segment_index2name, segment_times_info, (caption_model, caption_processor))

            print('----------------------------------------------------------------------------------------------------------------------------------------')
            # ---------------Step4: save video, audio and choosed frame segments-----------------------
            logger.info("Save all Segment")
            video_segment_cache_path = os.path.join(self.working_dir, '_cache', video_name)

            # Clean up existing cache directory
            if os.path.exists(video_segment_cache_path):
                shutil.rmtree(video_segment_cache_path, ignore_errors=True)
            os.makedirs(video_segment_cache_path, exist_ok=True)

            manager = multiprocessing.Manager()
            error_queue = manager.Queue()

            # OPTION 1: Most Efficient - Single Process (Recommended)
            # This approach loads the video file only once and processes all segments sequentially
            try:
                saving_all_segments(
                    video_segment_cache_path,
                    video_path,
                    segment_index2name,
                    segment_times_info,
                    error_queue,
                    video_output_format=self.video_output_format,
                    audio_output_format=self.audio_output_format,
                    frame_output_format=self.frame_output_format,
                    save_video=True,
                    save_audio=True,
                    save_frames=True
                )
                
                # Check for errors
                if not error_queue.empty():
                    error_message = error_queue.get()
                    with open('error_log_videorag.txt', 'a', encoding='utf-8') as log_file:
                        log_file.write(f"Video Name:{video_name} Error processing:\n{error_message}\n\n")
                    raise RuntimeError(error_message)

            except Exception as e:
                with open('error_log_videorag.txt', 'a', encoding='utf-8') as log_file:
                    log_file.write(f"Video Name:{video_name} Error processing:\n{str(e)}\n\n")
                raise RuntimeError(str(e))
            print('----------------------------------------------------------------------------------------------------------------------------------------')
            # -------------Step5: insert video segments information-----------------------
            segments_information = merge_segment_information(
                segment_index2name,
                segment_times_info,
            )
            manager.shutdown()
            loop.run_until_complete(self.video_segments.upsert(
                {video_name: segments_information}
            ))
            # -------------Step6: encode video segment features-----------------------
            loop.run_until_complete(self.video_segment_feature_vdb.upsert(
                video_name,
                segment_index2name,
                segment_times_info,
                self.video_output_format,
                self.frame_output_format,
            ))
            
            # Step6: delete the cache file
            video_segment_cache_path = os.path.join(self.working_dir, '_cache', video_name)
            if os.path.exists(video_segment_cache_path):
                shutil.rmtree(video_segment_cache_path, ignore_errors=True)
            
            # Step 7: saving current video information
            loop.run_until_complete(self._save_video_segments())
        
        loop.run_until_complete(self.ainsert(self.video_segments._data))

    def query(self, query: str, param: QueryParam = QueryParam()):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param))

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        if param.mode == "contextrag":
            response = await contextrag_query(
                query,
                self.entities_vdb,
                self.text_chunks,
                self.chunks_vdb,
                self.video_path_db,
                self.video_segments,
                self.video_segment_feature_vdb,
                self.chunk_entity_relation_graph,
                param,
                asdict(self),
            )
        else:
            raise ValueError(f"Unknown mode {param.mode}")
        await self._query_done()
        return response

    async def ainsert(self, new_video_segment):
        await self._insert_start()
        try:
            # ---------- chunking
            inserting_chunks = get_chunks(
                new_videos=new_video_segment,
                chunk_func=self.chunk_func,
                max_token_size=self.chunk_token_size,
            )
            _add_chunk_keys = await self.text_chunks.filter_keys(
                list(inserting_chunks.keys())
            )
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
            }
            if not len(inserting_chunks):
                logger.warning(f"All chunks are already in the storage")
                return
            logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")
            if self.enable_naive_rag:
                logger.info("Insert chunks for naive RAG")
                await self.chunks_vdb.upsert(inserting_chunks)

            # TODO: no incremental update for communities now, so just drop all
            await self.community_reports.drop()

            # ---------- extract/summary entity and upsert to graph
            logger.info("[Entity Extraction]...")
            maybe_new_kg, _, _ = await self.entity_extraction_func(
                inserting_chunks,
                knowledge_graph_inst=self.chunk_entity_relation_graph,
                entity_vdb=self.entities_vdb,
                global_config=asdict(self),
            )
            if maybe_new_kg is None:
                logger.warning("No new entities found")
                return
            self.chunk_entity_relation_graph = maybe_new_kg            
            # ---------- commit upsertings and indexing
            await self.text_chunks.upsert(inserting_chunks)
        finally:
            await self._insert_done()

    async def _insert_start(self):
        tasks = []
        for storage_inst in [
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_start_callback())
        await asyncio.gather(*tasks)

    async def _save_video_segments(self):
        tasks = []
        for storage_inst in [
            self.video_segment_feature_vdb,
            self.video_segments,
            self.video_path_db,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
    
    async def _insert_done(self):
        tasks = []
        for storage_inst in [
            self.text_chunks,
            self.llm_response_cache,
            self.community_reports,
            self.entities_vdb,
            self.chunks_vdb,
            self.chunk_entity_relation_graph,
            self.video_segment_feature_vdb,
            self.video_segments,
            self.video_path_db,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)

    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
