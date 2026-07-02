"""环境模板安全性测试。"""

from pathlib import Path


def test_env_example_does_not_contain_real_secret():
    """确保示例环境文件里没有误提交真实密钥。"""
    content = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "sk-cf1f8ceb7df941ea92028e2a68159efe" not in content
    assert "your_deepseek_api_key" in content
