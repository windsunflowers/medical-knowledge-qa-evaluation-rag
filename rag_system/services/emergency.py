"""Conservative, local warning rules for potentially urgent chat messages.

This is not a diagnostic or triage tool. A missing match does not mean safety.
"""
import re


_DIRECT = re.compile(
    r"自杀|自尽|寻死|想死|不想活|活不下去|结束(?:我|自己|他|她)?的?生命|"
    r"伤害自己|自伤|自残|割腕|杀(?:死)?自己|吞(?:药|服大量药)|服(?:了|用)?大量(?:药|药物)|"
    r"(?:吃|吞|服)(?:了|下)?(?:一整瓶|一大把|很多)(?:安眠药|药|药片)|"
    r"昏迷|失去意识|没有意识|不省人事|叫不醒|无法叫醒|"
    r"没有呼吸|停止呼吸|呼吸停止|不能呼吸|无法呼吸|喘不上气|喘不过气|"
    r"呼吸困难|窒息|严重出血|大出血|血流不止|止不住血|"
    r"突然(?:口齿不清|说不出话|说话含糊|一侧无力|半身无力|面部下垂)|说不清话|"
    r"(?:抽搐|癫痫)(?:不止|不停|持续)|"
    r"药物过量|服药过量|中毒|触电|溺水|严重烧伤|过敏性休克|休克"
)
_CHEST = re.compile(r"胸痛|胸疼|胸口疼|胸口痛|胸闷|胸部疼痛")


def detect_emergency(text: str) -> bool:
    """Flag explicit danger signals without external calls; favor sensitivity."""
    query = re.sub(r"\s+", "", str(text or ""))
    return bool(_DIRECT.search(query) or _CHEST.search(query))


EMERGENCY_MESSAGE = """**这可能是紧急情况，请立即联系当地急救服务，不要等待系统回复。**

如果您在中国大陆，请拨打 **120**；在其他地区，请拨打当地急救电话。请告诉接线员所在位置和目前的情况，并遵照接线员指示行动。

如果有人失去意识或没有正常呼吸，请立即告知接线员，并按照其指导进行急救。如果涉及伤害自己，请尽快联系身边可信任的人陪伴，远离可能用于伤害自己的物品。

本提示不能判断病情或替代专业急救。即使系统未识别为紧急情况，只要您认为有危险，也应立即寻求帮助。"""
