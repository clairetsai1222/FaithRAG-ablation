import os
import sys
import json
import pdb
import shutil
import asyncio
import multiprocessing
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import Callable, Dict, List, Optional, Type, Union, cast
import tiktoken
import logging
import torch


from ._llm import (
    LLMConfig,
    longervideos_llm_config,
    vllm_openai_api_complete,
    vllm_embedding,
)
from ._op import (
    chunking_by_token_size,
    chunking_by_video_segments,
    extract_entities,
    get_chunks,
    hypervideorag_query,
    hypervideorag_query_multiple_choice
)
from ._storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    NanoVectorDBVideoSegmentStorage,
    # NetworkXStorage,
    HyperStorage
)
from ._utils import (
    EmbeddingFunc,
    compute_mdhash_id,
    limit_async_func_call,
    wrap_embedding_func_with_attrs,
    convert_response_to_json,
    always_get_an_event_loop,
    logger,
    set_logger,
)


from .base import (
    BaseHypergraphStorage,
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    StorageNameSpace,
    QueryParam,
)

from ._videoutil import(
    split_video,
    speech_to_text,
    segment_caption,
    merge_segment_information,
    saving_video_segments,
)

tiktoken_cache_dir = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/tokenizer"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

assert os.path.exists(os.path.join(tiktoken_cache_dir, "9b5ad71b2ce5302211f9c61530b329a4922fc6a4")) 

def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    try:
        return asyncio.get_event_loop()

    except RuntimeError:
        logger.info("Creating a new event loop in main thread.")
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        return loop

@dataclass
class HyperVideoRAG:
    working_dir: str = field(
        default_factory=lambda: f"./videorag_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )
    
    # 获取当前日志级别
    current_log_level = logger.level
    log_level: str = field(default=current_log_level)

    # text chunking 指定文本分块
    chunk_func: Callable[
        [
            list[list[int]],  # 输入1：视频片段的时间索引列表（如 [[start_frame, end_frame], ...]）
            List[str],        # 输入2：每个视频片段对应的文本内容（如字幕或描述）
            tiktoken.Encoding,# 输入3：使用的 tokenizer 编码方式（用于计算 token 数量）
            Optional[int],    # 输入4：最大 token 数（可选）
        ],
        List[Dict[str, Union[str, int]]],  # 输出：分块后的文本及其元信息（如 chunk_id、content、start_time 等）
    ] = chunking_by_video_segments  # 默认使用的分块函数
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    tiktoken_model_name: str = "cl100k_base" # tiktoken 使用的模型名称，用于估计使用token数

    # entity extraction
    entity_extract_max_gleaning: int = 1
    entity_summary_to_max_tokens: int = 500
    entity_extraction_func: callable = extract_entities
    # hyperrag
    entity_additional_properties_to_max_tokens: int = 250
    relation_summary_to_max_tokens: int = 750
    relation_keywords_to_max_tokens: int = 100

    # embedding
    embedding_func: EmbeddingFunc = field(default_factory=lambda: vllm_embedding)
    embedding_batch_num: int = 32
    embedding_func_max_async: int = 16

    # Change to your LLM provider
    llm: LLMConfig = field(default_factory=longervideos_llm_config)
    # LLM hyperrag
    llm_model_func: callable = vllm_openai_api_complete  # hf_model_complete#
    # llm_model_name: str = "meta-llama/Llama-3.2-1B-Instruct"  #'meta-llama/Llama-3.2-1B'#'google/gemma-2-2b-it'
    llm_model_name: str = ""
    llm_model_max_token_size: int = 32768
    llm_model_max_async: int = 16
    llm_model_kwargs: dict = field(default_factory=dict)

    # storage
    key_string_value_json_storage_cls: Type[BaseKVStorage] = JsonKVStorage
    vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBStorage
    vector_db_storage_cls_kwargs: dict = field(default_factory=dict)
    vs_vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBVideoSegmentStorage
    # graph_storage_cls: Type[BaseGraphStorage] = NetworkXStorage
    enable_llm_cache: bool = True
    # hyperrag
    hypergraph_storage_cls: Type[BaseHypergraphStorage] = HyperStorage# storage

    # video
    threads_for_split: int = 10
    video_segment_length: int = 30 # seconds
    rough_num_frames_per_segment: int = 5 # frames
    fine_num_frames_per_segment: int = 15 # frames
    video_output_format: str = "mp4"
    audio_output_format: str = "mp3"
    video_embedding_batch_num: int = 2
    segment_retrieval_top_k: int = 4
    video_embedding_dim: int = 1024
    
    # query
    retrieval_topk_chunks: int = 2
    query_better_than_threshold: float = 0.2
    
    # graph mode
    enable_local: bool = True
    enable_naive_rag: bool = True

    # extension
    always_create_working_dir: bool = True
    addon_params: dict = field(default_factory=dict) # 扩展参数
    convert_response_to_json_func: callable = convert_response_to_json

    
    def __post_init__(self):
        """
        在 RAG 类的实例初始化后自动调用的方法。
        用于打印初始化参数、创建工作目录、初始化各类存储实例以及配置嵌入函数和大语言模型函数。
        支持 VideoRAG 和 HyperRAG 的功能。
        """
        # 根据类型设置不同的日志文件名
        log_filename = "HyperVideoRAG.log" 
        log_file = os.path.join(self.working_dir, log_filename)
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        set_logger(log_file)
        logger.setLevel(self.log_level)

        logger.info(f"Logger initialized for working directory: {self.working_dir}")

        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self).items()])
        logger.debug(f"RAG init with param:\n\n  {_print_config}\n")
        
        # 创建工作目录 - 合并两种逻辑
        if not os.path.exists(self.working_dir):
            if hasattr(self, 'always_create_working_dir') and self.always_create_working_dir:
                logger.info(f"Creating working directory {self.working_dir}")
                os.makedirs(self.working_dir)
            else:
                logger.info(f"Creating working directory {self.working_dir}")
                os.makedirs(self.working_dir)

        # 初始化视频路径数据库存储实例
        self.video_path_db = self.key_string_value_json_storage_cls(
            namespace="video_path", global_config=asdict(self)
        )
        
        # 初始化视频片段信息存储实例
        self.video_segments = self.key_string_value_json_storage_cls(
            namespace="video_segments", global_config=asdict(self)
        )

        # # 完整文档存储
        # self.full_docs = self.key_string_value_json_storage_cls(
        #     namespace="full_docs", global_config=asdict(self)
        # )

        # 初始化文本分块信息存储实例
        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks", global_config=asdict(self)
        )

        # 根据是否启用 LLM 缓存，初始化 LLM 响应缓存存储实例
        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache", global_config=asdict(self)
            )
            if self.enable_llm_cache
            else None
        )

        # 初始化文本块与实体关系图存储实例
        self.chunk_entity_relation_hypergraph = self.hypergraph_storage_cls(
            namespace="chunk_entity_relation", global_config=asdict(self)
        )

        # 配置嵌入函数，限制异步调用数量并包装嵌入函数
        self.embedding_func = limit_async_func_call(self.llm.embedding_func_max_async)(
            wrap_embedding_func_with_attrs(
                embedding_dim=self.llm.embedding_dim,
                max_token_size=self.llm.embedding_max_token_size,
                model_name=self.llm.embedding_model_name
            )(self.llm.embedding_func)
        )
        
        # 根据是否启用本地模式，初始化实体向量数据库存储实例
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

        # 关系向量数据库存储
        self.relationships_vdb = (
            self.vector_db_storage_cls(
                namespace="relationships",
                global_config=asdict(self),
                embedding_func=self.embedding_func,
                meta_fields={"id_set"},
            )
            if self.enable_local
            else None
        )
        
        # 根据是否启用朴素 RAG 模式，初始化文本块向量数据库存储实例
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
        
        # 限制llm函数的异步调用数量，并设置缓存
        self.llm.best_model_func = limit_async_func_call(self.llm.best_model_max_async)(
            partial(
                self.llm.best_model_func, 
                hashing_kv=self.llm_response_cache,
                **self.llm_model_kwargs, #hyperrag
                )
        )
        self.llm.cheap_model_func = limit_async_func_call(self.llm.cheap_model_max_async)(
            partial(
                self.llm.cheap_model_func, 
                hashing_kv=self.llm_response_cache,
                **self.llm_model_kwargs, #hyperrag
                )
        )
        
    def insert_video(self, video_path_list=None):
        # 获取一个有效的异步事件循环
        loop = always_get_an_event_loop()
        # asr_model = WhisperModel(f"/inspire/hdd/global_user/zhujialing-p-zhujialing/models/faster-whisper-large-v3")
        # asr_model.logger.setLevel(logging.WARNING)
        for video_path in video_path_list:
            # ---------------------Step0: check the existence-----------------------
            video_name = os.path.basename(video_path).split('.')[0]
            if video_name in self.video_segments._data:
                logger.info(f"Find the video named {os.path.basename(video_path)} in storage and skip it.")
                continue
            loop.run_until_complete(self.video_path_db.upsert(
                {video_name: video_path}
            ))
            
            # ---------------------Step1: split the videos-----------------------
            segment_index2name, segment_times_info = split_video(
                video_path, 
                self.working_dir, 
                self.video_segment_length,
                self.rough_num_frames_per_segment,
                self.audio_output_format,
            )
            
            # ---------------Step2: obtain transcript with whisper----------------
            transcripts = speech_to_text(
                video_name, 
                self.working_dir, 
                segment_index2name,
                self.audio_output_format
            )
            
            # ---------------Step3: saving video segments **as well as** obtain caption with vision language model--------------
            manager = multiprocessing.Manager()
            captions = manager.dict()
            error_queue = manager.Queue()
            
                # 创建一个进程，用于保存视频片段
            process_saving_video_segments = multiprocessing.Process(
                target=saving_video_segments,
                args=(
                    video_name,
                    video_path,
                    self.working_dir,
                    segment_index2name,
                    segment_times_info,
                    error_queue,
                    self.video_output_format,
                )
            )
            
            # 创建一个进程，用于获取视频片段的字幕
            process_segment_caption = multiprocessing.Process(
                target=segment_caption,
                args=(
                    video_name,
                    video_path,
                    segment_index2name,
                    transcripts,
                    segment_times_info,
                    captions,
                    error_queue,
                )
            )
            
            process_saving_video_segments.start()
            process_segment_caption.start()
            process_saving_video_segments.join()
            process_segment_caption.join()
            
            # 检查两个进程是否有错误信息，若有则停止处理
            while not error_queue.empty():
                error_message = error_queue.get()
                with open('error_log_videorag.txt', 'a', encoding='utf-8') as log_file:
                    log_file.write(f"Video Name:{video_name} Error processing:\n{error_message}\n\n")
                raise RuntimeError(error_message)
            
            # -------------Step4: insert video segments information-----------------------
            segments_information = merge_segment_information(
                segment_index2name,
                segment_times_info,
                transcripts,
                captions,
            )
            manager.shutdown()
            loop.run_until_complete(self.video_segments.upsert(
                {video_name: segments_information}
            ))
            
            # -------------Step5: encode video segment features-----------------------
            loop.run_until_complete(self.video_segment_feature_vdb.upsert(
                video_name,
                segment_index2name,
                self.video_output_format,
            ))
            
            # ------------------------Step6: delete the cache file-----------------------
            video_segment_cache_path = os.path.join(self.working_dir, '_cache', video_name)
            if os.path.exists(video_segment_cache_path):
                shutil.rmtree(video_segment_cache_path)
            
            # ------------------------Step 7: saving current video information-----------------------
            loop.run_until_complete(self._save_video_segments())
        
        loop.run_until_complete(self.ainsert(self.video_segments._data))

    async def ainsert(self, new_video_segment):
        try:
            
            # ---------- chunking
            # pdb.set_trace()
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
            ### hyperag
            # pdb.set_trace()
            # --------------------插入文本块到向量数据库中----------------------------------
            await self.chunks_vdb.upsert(inserting_chunks)
            # -------------------------实体提取--------------------------------------------
            logger.info("[Entity Extraction]...")
            maybe_new_kg = await extract_entities(
                inserting_chunks,
                knowledge_hypergraph_inst=self.chunk_entity_relation_hypergraph,
                entity_vdb=self.entities_vdb,
                relationships_vdb=self.relationships_vdb,
                global_config=asdict(self),
            )
            if maybe_new_kg is None:
                logger.warning("No new entities and relationships found")
                return
            # -----------------------更新存储--------------------------------------------
            # 更新知识超图存储实例为新提取的知识图谱
            logger.info("[Entity Extraction Finished]")
            self.chunk_entity_relation_hypergraph = maybe_new_kg
            # await self.full_docs.upsert(inserting_chunks)
            await self.text_chunks.upsert(inserting_chunks)
        finally:
            await self._insert_done()


    async def _insert_start(self):
        """启动插入操作前的准备工作"""
        tasks = []
        for storage_inst in [
            self.chunk_entity_relation_hypergraph,  # 更改为超图实例
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_start_callback())
        await asyncio.gather(*tasks)

    async def _insert_done(self):
        """完成插入操作后的清理工作"""
        tasks = []
        for storage_inst in [
            self.text_chunks,
            self.llm_response_cache,
            self.entities_vdb,
            self.relationships_vdb,  # 添加关系向量数据库
            self.chunks_vdb,
            self.chunk_entity_relation_hypergraph,  # 更改为超图实例
            self.video_segment_feature_vdb,
            self.video_segments,
            self.video_path_db,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)

    def query(self, query: str, param: QueryParam = QueryParam()):
        """
        同步查询方法，用于发起查询请求并等待异步查询结果。

        Args:
            query (str): 要查询的文本内容。
            param (QueryParam, optional): 查询参数，默认为 QueryParam() 的默认实例。

        Returns:
            异步查询方法 `aquery` 的执行结果。
        """
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param))

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        """
        异步查询方法，根据指定的Query模式调用相应的查询函数。

        Args:
            query (str): 要查询的文本内容
            param (QueryParam, optional): 查询参数，包含查询模式等信息

        Raises:
            ValueError: 当传入的查询模式未知时抛出此异常

        Returns:
            异步查询的响应结果
        """
        if param.mode == "hypervideorag":
            response = await hypervideorag_query(
                query,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                self.chunks_vdb,
                self.video_path_db,
                self.video_segments,
                self.video_segment_feature_vdb,
                self.chunk_entity_relation_hypergraph,
                param,
                asdict(self),
            )
        # NOTE: update here
        elif param.mode == "hypervideorag_multiple_choice":
            response = await hypervideorag_query_multiple_choice(
                query,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                self.chunks_vdb,
                self.video_path_db,
                self.video_segments,
                self.video_segment_feature_vdb,
                self.chunk_entity_relation_hypergraph,
                param,
                asdict(self),
            )
        else:
            raise ValueError(f"Unknown mode {param.mode}")
        await self._query_done()
        return response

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
    


    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
