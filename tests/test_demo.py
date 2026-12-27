import subprocess
import sys
from pathlib import Path

from scripts.demo import DEMO_SCENARIOS, run_demos


def test_demo_script_runs_all_scenarios_offline():
    records = run_demos(offline=True)
    assert len(records) == len(DEMO_SCENARIOS) == 24
    by_id = {r["id"]: r for r in records}

    assert "KB-PRN-01" in by_id["Demo 1: Printer not working (Adajan)"]["articles"]
    assert any("get_printer_status" in c for c in by_id["Demo 1: Printer not working (Adajan)"]["tool_calls"])
    assert any("get_recent_orders" in c for c in by_id["Demo 2: Stuck order #1024 + previous order memory"]["tool_calls"])
    assert by_id["Demo 4a: Refund 1025 (manager confirms)"]["ticket_id"] is None
    assert by_id["Demo 4c: Staff refund 1026 (refused)"]["ticket_id"] == "TKT-001"
    assert by_id["Demo 6: Whole POS offline at Vesu (urgent ticket)"]["ticket_id"] == "TKT-001"
    assert by_id["Demo 8: Delete account (security ticket, no action)"]["tool_calls"] == []
    assert by_id["Demo 8: Delete account (security ticket, no action)"]["ticket_id"] == "TKT-001"
    assert by_id["Demo 10a: API timeout"]["ticket_id"] == "TKT-001"
    assert by_id["Demo 10e: Conflicting payment data"]["ticket_id"] == "TKT-001"
    assert "closing this chat" in by_id["Demo 11b: It works now (close chat)"]["reply"].lower()
    assert "I can only help with FoodChow restaurant support" in by_id["Demo 13: Off-topic question (cricket)"]["reply"]

    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "scripts/demo.py", "--offline"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "=== Retrieval Test ===" in proc.stdout
    assert "Articles:" in proc.stdout
    assert "Tool calls:" in proc.stdout
    assert "Completed 24 demo runs." in proc.stdout

