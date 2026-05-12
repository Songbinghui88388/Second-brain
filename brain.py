"""
第二大脑助理 —— 基于DeepSeek V4 Pro的多Agent长链推理系统
核心特性：
1. 多Agent协作：协调Agent、检索Agent、总结Agent各司其职
2. 长链推理：支持多轮检索与自省，直到信息充分
3. 私域知识库RAG：本地向量索引，保护隐私
4. 记忆与上下文：维护对话历史，支持多跳追问

运行步骤：
1. pip install openai chromadb sentence-transformers pydantic
2. 设置环境变量 DEEPSEEK_API_KEY=your_key
3. 修改代码中的 model_name（若没有v4-pro，可改为 deepseek-chat）
4. python second_brain.py
"""

import os
import json
from typing import List, Dict, Optional
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
from pydantic import BaseModel

# ------------------- 配置区 -------------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-your-key")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"  # 官方端点，也可自定义
MODEL_NAME = "deepseek-v4-pro"  # 若暂无此模型，可换为 deepseek-chat

# 初始化DeepSeek客户端（兼容OpenAI格式）
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

# ------------------- 私域知识库（模拟数据 + 向量存储） -------------------
# 这里模拟用户的私域文档：聊天、邮件、笔记
PRIVATE_DOCS = [
    {"source": "微信-张三", "date": "2025-01-10", "content": "张三说：我去年买的ThinkPad X1 Carbon Gen 11特别好用，i7-1355U/16G/512G，现在降价了只要8999。"},
    {"source": "邮件-李四", "date": "2025-01-12", "content": "李四邮件：附件里我对比了MacBook Pro M3和X1 Carbon，MacBook续航更长但生态封闭，X1 Carbon更轻便且接口全。"},
    {"source": "笔记", "date": "2025-01-15", "content": "个人需求：换笔记本，预算1万以内，需要经常出差所以重量<1.3kg，屏幕要2K以上，最好支持5G模块。"},
    {"source": "微信-王五", "date": "2025-01-18", "content": "王五推荐：华为MateBook X Pro 2024款，微绒外观，980g，触屏，但接口少需扩展坞。"},
    {"source": "笔记", "date": "2025-02-01", "content": "最终决定：买X1 Carbon Gen11，从官网定制加装LTE模块，总价9499，满足所有需求。"},
    {"source": "微信-赵六", "date": "2025-02-05", "content": "赵六提醒：别忘了领京东的笔记本优惠券，满8000减300，到2月10日截止。"},
]

# 初始化Chroma客户端（本地持久化）
chroma_client = chromadb.PersistentClient(path="./my_knowledge_db")
# 使用免费的sentence-transformers作为嵌入模型（可替换为DeepSeek嵌入，若提供）
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.get_or_create_collection(
    name="my_second_brain",
    embedding_function=sentence_transformer_ef
)

# 填充数据（已存在则跳过）
if collection.count() == 0:
    for idx, doc in enumerate(PRIVATE_DOCS):
        collection.add(
            documents=[doc["content"]],
            metadatas=[{"source": doc["source"], "date": doc["date"]}],
            ids=[str(idx)]
        )
    print(f"✅ 已加载 {len(PRIVATE_DOCS)} 条私域文档")
else:
    print(f"✅ 知识库已有 {collection.count()} 条记录")

# ------------------- Agent 定义 -------------------
class RetrievalAgent:
    """
    检索Agent：负责将用户模糊问题改写为精准检索查询，并从向量库中检索。
    能够进行多维度改写以覆盖不同角度的信息。
    """
    def __init__(self):
        self.collection = collection

    def rewrite_query(self, question: str) -> List[str]:
        """利用LLM生成多个检索子查询，提高召回率"""
        prompt = f"""你是一个查询改写专家。用户问题："{question}"
请生成2-3个不同的检索查询，以覆盖可能的相关信息（如关键词、近义词、时间范围等）。
直接输出JSON列表，例如：["查询1", "查询2"]，不要其他内容。"""
        
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            response_format={"type": "json_object"}  # 期望返回JSON
        )
        try:
            query_list = json.loads(response.choices[0].message.content)
            # 兼容可能的格式
            if isinstance(query_list, dict) and "queries" in query_list:
                query_list = query_list["queries"]
            elif not isinstance(query_list, list):
                query_list = [question]  # 降级
            return query_list[:3]
        except:
            return [question]

    def retrieve(self, queries: List[str], top_k: int = 3) -> List[Dict]:
        """执行检索，返回去重后的文档列表"""
        all_docs = []
        seen_ids = set()
        for q in queries:
            results = self.collection.query(query_texts=[q], n_results=top_k)
            for i, doc_id in enumerate(results['ids'][0]):
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_docs.append({
                        "content": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i]
                    })
        return all_docs

class SummarizationAgent:
    """
    总结Agent：基于检索到的文档和用户原始问题，进行多跳推理并生成精确答案。
    具备自我验证能力：若信息不足，会返回需要补充的信息方向。
    """
    def __init__(self):
        pass

    def answer(self, question: str, context_docs: List[Dict], 
               previous_context: str = "") -> Dict:
        """返回答案，如果信息不足则标记need_more_info并提供新查询建议"""
        # 构建上下文
        context_str = ""
        for i, doc in enumerate(context_docs):
            context_str += f"[{i+1}] {doc['metadata']['source']} ({doc['metadata']['date']}): {doc['content']}\n"
        
        system_prompt = """你是一个严谨的第二大脑助理，擅长跨文档推理。
你需要根据提供的上下文回答用户问题。如果信息充分，请给出明确答案并引用来源。
如果信息不足或存在矛盾，你需要指出缺失点，并建议一个具体的检索查询来补充信息。
输出必须是JSON格式，包含两个字段：
- "answer": 你的回答，如果信息不足则说明需要什么信息
- "need_more_info": true/false，表示是否需要进一步检索
- "new_query": 如果需要更多信息，提供一个具体的检索查询字符串；否则为空字符串"""

        user_content = f"""用户问题：{question}
检索到的上下文：
{context_str}
历史推理上下文（若有）：{previous_context}"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        try:
            result = json.loads(response.choices[0].message.content)
            return result
        except:
            return {
                "answer": "对不起，我暂时无法处理该问题。",
                "need_more_info": False,
                "new_query": ""
            }

class CoordinatorAgent:
    """
    协调Agent：控制整个长链推理流程。
    它调度检索Agent获取信息，调用总结Agent分析，若信息不足则迭代进行多轮检索，
    直到得到满意答案或达到最大步数。
    这体现了多Agent协作和长链推理的核心。
    """
    def __init__(self, max_hops: int = 3):
        self.retriever = RetrievalAgent()
        self.summarizer = SummarizationAgent()
        self.max_hops = max_hops
        self.conversation_history = []  # 可用于多轮对话

    def run(self, question: str) -> str:
        print(f"\n🤔 用户提问：{question}")
        print("="*60)
        
        # 第一步：查询改写与初始检索
        queries = self.retriever.rewrite_query(question)
        print(f"🔍 检索子查询：{queries}")
        retrieved_docs = self.retriever.retrieve(queries, top_k=3)
        
        # 迭代推理循环
        all_context_docs = retrieved_docs.copy()  # 累积上下文
        previous_context = ""
        final_answer = ""
        hop = 1

        while hop <= self.max_hops:
            print(f"\n⚡ 推理跳数 {hop}/{self.max_hops}")
            # 调用总结Agent评估当前信息
            summary_result = self.summarizer.answer(
                question=question,
                context_docs=all_context_docs,
                previous_context=previous_context
            )
            
            need_more = summary_result.get("need_more_info", False)
            partial_answer = summary_result.get("answer", "")
            new_query = summary_result.get("new_query", "")
            
            print(f"📝 当前推理：{partial_answer}")
            
            if not need_more or hop == self.max_hops:
                # 信息足够或达到最大步数，结束
                final_answer = partial_answer
                break
            else:
                # 需要更多信息，发起新检索
                print(f"🔄 需要补充信息，新查询：{new_query}")
                additional_docs = self.retriever.retrieve([new_query], top_k=2)
                # 去重合并
                existing_ids = {doc['metadata']['source']+doc['content'] for doc in all_context_docs}
                for doc in additional_docs:
                    doc_id = doc['metadata']['source']+doc['content']
                    if doc_id not in existing_ids:
                        all_context_docs.append(doc)
                        existing_ids.add(doc_id)
                previous_context = partial_answer
                hop += 1
        
        print("\n🎯 最终回答：")
        print(final_answer)
        return final_answer

# ------------------- 主程序 -------------------
if __name__ == "__main__":
    coordinator = CoordinatorAgent(max_hops=3)
    
    # 示例1：简单单跳问题
    coordinator.run("我最终决定买哪款笔记本？花了多少钱？")
    
    # 示例2：需要多跳推理的问题（跨聊天、邮件、笔记）
    coordinator.run("张三推荐了什么型号？和华为MateBook比哪个更适合我？提醒一下优惠券情况。")
    
    # 示例3：需要主动预警（如优惠券到期）
    # 在实际系统中，这可以做成定时任务，由Agent主动推送提醒