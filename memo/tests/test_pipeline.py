"""流水线阈值测试。"""

from datetime import timedelta

from app.memo import pipeline as pipeline_module


def test_pipeline_thresholds_are_tightened_for_demo():
    """本地演示模式下应更快触发 L1/L2/persona 沉淀。"""
    assert pipeline_module.EXTRACT_CONVERSATION_THRESHOLD == 1
    assert pipeline_module.L2_MEMORY_THRESHOLD == 3
    assert pipeline_module.PERSONA_SCENARIO_THRESHOLD == 1
    assert pipeline_module.L2_INTERVAL == timedelta(minutes=10)
    assert pipeline_module.PERSONA_INTERVAL == timedelta(hours=6)
