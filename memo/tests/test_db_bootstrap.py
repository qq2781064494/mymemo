"""环境模板安全性测试。"""

from pathlib import Path


def test_env_example_does_not_contain_real_secret():
    """确保示例环境文件里没有误提交真实密钥。"""
    # 直接从仓库根目录读取模板文件，避免测试依赖当前执行目录。
    content = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    # 既要防止历史真实 key 再次泄漏，也要确认占位符文本还在，避免模板被清空。
    assert "sk-cf1f8ceb7df941ea92028e2a68159efe" not in content
    assert "your_deepseek_api_key" in content
