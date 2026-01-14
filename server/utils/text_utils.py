import re
from typing import List, Dict, Optional, Tuple


class TextProcessor:
    """文本处理工具类"""

    # 情感标签映射
    EMOTION_MAP = {
        "<|HAPPY|>": "😊",
        "<|SAD|>": "😔",
        "<|ANGRY|>": "😡",
        "<|NEUTRAL|>": "",
        "<|FEARFUL|>": "😰",
        "<|DISGUSTED|>": "🤢",
        "<|SURPRISED|>": "😮",
        "<|EMO_UNKNOWN|>": ""
    }

    # 事件标签映射
    EVENT_MAP = {
        "<|BGM|>": "🎼",
        "<|Speech|>": "",
        "<|Applause|>": "👏",
        "<|Laughter|>": "😀",
        "<|Cry|>": "😭",
        "<|Sneeze|>": "🤧",
        "<|Cough|>": "🤧",
        "<|Breath|>": "",
        "<|Sing|>": "",
        "<|Speech_Noise|>": "",
        "<|Event_UNK|>": ""
    }

    # 语言标签映射
    LANG_MAP = {
        "<|zh|>": "zh",
        "<|en|>": "en",
        "<|yue|>": "yue",
        "<|ja|>": "ja",
        "<|ko|>": "ko",
        "<|nospeech|>": "nospeech"
    }

    @staticmethod
    def extract_emotion(text: str) -> Optional[str]:
        """
        提取情感标签

        Args:
            text: 原始文本

        Returns:
            Optional[str]: 情感标签
        """
        for emo_tag in TextProcessor.EMOTION_MAP.keys():
            if emo_tag in text:
                return emo_tag.replace("<|", "").replace("|>", "")
        return None

    @staticmethod
    def extract_events(text: str) -> List[str]:
        """
        提取事件标签

        Args:
            text: 原始文本

        Returns:
            List[str]: 事件标签列表
        """
        events = []
        for event_tag in TextProcessor.EVENT_MAP.keys():
            if event_tag in text:
                event_name = event_tag.replace("<|", "").replace("|>", "")
                events.append(event_name)
        return events

    @staticmethod
    def extract_language(text: str) -> str:
        """
        提取语言标签

        Args:
            text: 原始文本

        Returns:
            str: 语言代码
        """
        for lang_tag, lang_code in TextProcessor.LANG_MAP.items():
            if lang_tag in text:
                return lang_code
        return "auto"

    @staticmethod
    def clean_text(text: str) -> str:
        """
        清理文本，移除所有特殊标签

        Args:
            text: 原始文本

        Returns:
            str: 清理后的文本
        """
        # 移除所有尖括号标签
        cleaned = re.sub(r'<\|[^>]+\|>', '', text)
        # 清理多余空格
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned

    @staticmethod
    def format_rich_text(text: str) -> Tuple[str, Optional[str], List[str]]:
        """
        格式化富文本，提取文字、情感和事件

        Args:
            text: SenseVoice原始输出文本

        Returns:
            Tuple[str, Optional[str], List[str]]: (纯文字, 情感, 事件列表)
        """
        # 提取信息
        emotion = TextProcessor.extract_emotion(text)
        events = TextProcessor.extract_events(text)
        clean_text = TextProcessor.clean_text(text)

        return clean_text, emotion, events

    @staticmethod
    def add_emojis_to_text(text: str, emotion: Optional[str] = None,
                          events: List[str] = None) -> str:
        """
        为文本添加表情符号

        Args:
            text: 纯文本
            emotion: 情感标签
            events: 事件标签列表

        Returns:
            str: 带表情符号的文本
        """
        result = text

        # 添加事件表情符号（通常在前面）
        if events:
            for event in events:
                event_tag = f"<|{event}|>"
                if event_tag in TextProcessor.EVENT_MAP:
                    emoji = TextProcessor.EVENT_MAP[event_tag]
                    if emoji and emoji not in result:
                        result = emoji + " " + result

        # 添加情感表情符号（通常在后面）
        if emotion:
            emo_tag = f"<|{emotion}|>"
            if emo_tag in TextProcessor.EMOTION_MAP:
                emoji = TextProcessor.EMOTION_MAP[emo_tag]
                if emoji and not result.endswith(emoji):
                    result = result + " " + emoji

        return result.strip()

    @staticmethod
    def calculate_confidence(text: str) -> float:
        """
        计算文本置信度（简单实现）

        Args:
            text: 识别文本

        Returns:
            float: 置信度分数 (0.0-1.0)
        """
        if not text or text.strip() == "":
            return 0.0

        # 简单基于文本长度和内容质量的置信度计算
        # 这是一个简化的实现，实际应该基于模型的输出概率
        length_score = min(len(text) / 100.0, 1.0)  # 长度分数
        quality_score = 1.0 if len(text.split()) > 1 else 0.5  # 内容质量分数

        return min(length_score * quality_score, 1.0)

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """
        将文本分割为句子

        Args:
            text: 输入文本

        Returns:
            List[str]: 句子列表
        """
        # 中英文句子分割
        sentences = re.split(r'(?<=[.!?。！？])', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    @staticmethod
    def validate_text(text: str) -> bool:
        """
        验证文本是否有效

        Args:
            text: 输入文本

        Returns:
            bool: 是否有效
        """
        if not text or not isinstance(text, str):
            return False

        cleaned = TextProcessor.clean_text(text)
        return len(cleaned.strip()) > 0
