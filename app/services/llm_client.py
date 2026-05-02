import json
import asyncio
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from openai import AsyncOpenAI

from ..config import settings
from ..models.enums import SentimentLabel, CategoryLabel


@dataclass
class LLMResponse:
    success: bool
    content: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    usage: Optional[Dict[str, int]] = None


@dataclass
class TicketAnalysisResult:
    success: bool
    sentiment_label: SentimentLabel = SentimentLabel.UNKNOWN
    sentiment_score: float = 0.0
    category_label: CategoryLabel = CategoryLabel.OTHER
    category_confidence: float = 0.0
    ai_analysis: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        self.api_key = api_key or settings.SILICONFLOW_API_KEY
        self.base_url = base_url or settings.SILICONFLOW_BASE_URL
        self.model = model or settings.SILICONFLOW_MODEL
        self.timeout = timeout or settings.SILICONFLOW_TIMEOUT
        self.max_tokens = max_tokens or settings.SILICONFLOW_MAX_TOKENS
        self.temperature = temperature or settings.SILICONFLOW_TEMPERATURE
        
        self._client: Optional[AsyncOpenAI] = None
    
    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client
    
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> LLMResponse:
        client = self._get_client()
        
        try:
            kwargs = {
                "model": model or self.model,
                "messages": messages,
                "max_tokens": max_tokens or self.max_tokens,
                "temperature": temperature or self.temperature,
            }
            
            if response_format:
                kwargs["response_format"] = response_format
            
            response = await client.chat.completions.create(**kwargs)
            
            if not response.choices or len(response.choices) == 0:
                return LLMResponse(
                    success=False,
                    error="No response choices returned from LLM"
                )
            
            content = response.choices[0].message.content
            
            usage = None
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            
            return LLMResponse(
                success=True,
                content=content,
                raw_response=response.model_dump(),
                usage=usage
            )
            
        except Exception as e:
            return LLMResponse(
                success=False,
                error=f"LLM API call failed: {str(e)}"
            )
    
    async def close(self):
        if self._client:
            await self._client.close()
            self._client = None


DEFAULT_ANALYSIS_PROMPT = """你是一个专业的客户服务工单分析助手。请分析以下工单内容，完成两项任务：
1. 情感分析：判断客户的情绪状态
2. 业务分类：将工单归类到合适的业务类别

工单信息：
标题：{title}
描述：{description}

请严格按照以下JSON格式返回结果，不要添加任何其他内容：
{{
    "sentiment": {{
        "label": "positive/neutral/negative",
        "score": 0.0到1.0之间的浮点数,
        "reason": "简短说明为什么判断为此情绪"
    }},
    "category": {{
        "label": "billing/technical/product/account/feedback/other",
        "confidence": 0.0到1.0之间的浮点数,
        "reason": "简短说明为什么归类为此类别"
    }},
    "summary": "工单内容的简短摘要（不超过50字）",
    "keywords": ["关键词1", "关键词2", "关键词3"]
}}

分类说明：
- billing: 账单、支付、费用、退款相关问题
- technical: 技术故障、系统错误、功能无法使用
- product: 产品功能建议、使用问题、产品咨询
- account: 账户登录、密码、个人信息、权限问题
- feedback: 意见反馈、投诉、建议
- other: 无法归类到以上类别的问题

情感分数说明：
- 1.0表示非常积极/满意
- 0.5表示中性
- 0.0表示非常消极/愤怒"""


class TicketAnalyzer:
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        retry_count: Optional[int] = None,
        retry_delay: Optional[float] = None,
    ):
        self.llm_client = llm_client or LLMClient()
        self.retry_count = retry_count or settings.AI_ANALYSIS_RETRY_COUNT
        self.retry_delay = retry_delay or settings.AI_ANALYSIS_RETRY_DELAY
    
    def _build_prompt(self, title: str, description: str) -> str:
        return DEFAULT_ANALYSIS_PROMPT.format(
            title=title or "",
            description=description or ""
        )
    
    def _parse_sentiment_label(self, label: str) -> SentimentLabel:
        label_map = {
            "positive": SentimentLabel.POSITIVE,
            "neutral": SentimentLabel.NEUTRAL,
            "negative": SentimentLabel.NEGATIVE,
        }
        return label_map.get(label.lower(), SentimentLabel.UNKNOWN)
    
    def _parse_category_label(self, label: str) -> CategoryLabel:
        label_map = {
            "billing": CategoryLabel.BILLING,
            "technical": CategoryLabel.TECHNICAL,
            "product": CategoryLabel.PRODUCT,
            "account": CategoryLabel.ACCOUNT,
            "feedback": CategoryLabel.FEEDBACK,
            "other": CategoryLabel.OTHER,
        }
        return label_map.get(label.lower(), CategoryLabel.OTHER)
    
    def _validate_score(self, score: Any, default: float = 0.5) -> float:
        try:
            num = float(score)
            return max(0.0, min(1.0, num))
        except (TypeError, ValueError):
            return default
    
    def _parse_llm_response(self, response: LLMResponse) -> TicketAnalysisResult:
        if not response.success:
            return TicketAnalysisResult(
                success=False,
                error=response.error or "LLM call failed"
            )
        
        if not response.content:
            return TicketAnalysisResult(
                success=False,
                error="Empty response from LLM"
            )
        
        try:
            content = response.content.strip()
            
            if content.startswith("```"):
                lines = content.split("\n")
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].startswith("```"):
                    lines = lines[:-1]
                content = "\n".join(lines).strip()
            
            data = json.loads(content)
            
            sentiment_data = data.get("sentiment", {})
            category_data = data.get("category", {})
            
            sentiment_label = self._parse_sentiment_label(
                sentiment_data.get("label", "neutral")
            )
            sentiment_score = self._validate_score(
                sentiment_data.get("score", 0.5)
            )
            
            category_label = self._parse_category_label(
                category_data.get("label", "other")
            )
            category_confidence = self._validate_score(
                category_data.get("confidence", 0.5)
            )
            
            ai_analysis = {
                "sentiment_reason": sentiment_data.get("reason"),
                "category_reason": category_data.get("reason"),
                "summary": data.get("summary"),
                "keywords": data.get("keywords", []),
                "raw_response": data,
                "usage": response.usage,
            }
            
            return TicketAnalysisResult(
                success=True,
                sentiment_label=sentiment_label,
                sentiment_score=sentiment_score,
                category_label=category_label,
                category_confidence=category_confidence,
                ai_analysis=ai_analysis,
            )
            
        except json.JSONDecodeError as e:
            return TicketAnalysisResult(
                success=False,
                error=f"Failed to parse LLM response as JSON: {str(e)}"
            )
        except Exception as e:
            return TicketAnalysisResult(
                success=False,
                error=f"Error processing LLM response: {str(e)}"
            )
    
    async def analyze(
        self,
        title: str,
        description: str,
        retry_count: Optional[int] = None,
    ) -> TicketAnalysisResult:
        max_attempts = retry_count or self.retry_count
        last_error = None
        
        for attempt in range(max_attempts):
            messages = [
                {
                    "role": "system",
                    "content": "你是一个专业的客户服务工单分析助手。请严格按照JSON格式返回分析结果。"
                },
                {
                    "role": "user",
                    "content": self._build_prompt(title, description)
                }
            ]
            
            response = await self.llm_client.chat_completion(
                messages=messages,
                response_format={"type": "json_object"},
            )
            
            result = self._parse_llm_response(response)
            
            if result.success:
                return result
            
            last_error = result.error
            
            if attempt < max_attempts - 1:
                await asyncio.sleep(self.retry_delay)
        
        return TicketAnalysisResult(
            success=False,
            error=f"Analysis failed after {max_attempts} attempts. Last error: {last_error}"
        )
