"""Checkpointer 工厂测试：内存模式、SQLite 路径配置与无包时的优雅降级。"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from langgraph.checkpoint.memory import MemorySaver

import agent


def test_get_checkpointer_memory_mode():
    cp = agent.get_checkpointer(":memory:")
    assert isinstance(cp, MemorySaver)


def test_get_checkpointer_returns_valid_saver(tmp_path):
    """无论是否安装 langgraph-checkpoint-sqlite，都必须返回可用 checkpointer。"""
    db_file = str(tmp_path / "state.sqlite")
    cp = agent.get_checkpointer(db_file)
    assert cp is not None
    # 能成功编译面试状态机
    graph = agent.build_interview_graph(cp)
    assert graph is not None
