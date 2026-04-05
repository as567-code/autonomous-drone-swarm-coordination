"""Tests for MAVLinkBridge connection management."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.comms.mavlink_bridge import (
    ConnectionHealth,
    MAVLinkBridge,
    MAVLinkConnection,
    MAVLinkMessage,
)


class TestConnectionHealth:
    def test_default_not_alive(self):
        h = ConnectionHealth()
        assert h.is_alive is False
        assert h.messages_received == 0

    def test_tracking_counts(self):
        h = ConnectionHealth()
        h.messages_sent = 10
        h.messages_received = 20
        assert h.messages_sent == 10
        assert h.messages_received == 20


class TestMAVLinkMessage:
    def test_creation(self):
        msg = MAVLinkMessage(system_id=1, msg_type="HEARTBEAT", payload={"type": 2})
        assert msg.system_id == 1
        assert msg.msg_type == "HEARTBEAT"
        assert msg.timestamp > 0


class TestMAVLinkBridge:
    def test_connection_string_generation(self):
        bridge = MAVLinkBridge(num_agents=5, base_port=14550, port_stride=10)
        assert bridge._connection_string(0) == "udp:127.0.0.1:14550"
        assert bridge._connection_string(1) == "udp:127.0.0.1:14560"
        assert bridge._connection_string(19) == "udp:127.0.0.1:14740"

    def test_get_nonexistent_connection_raises(self):
        bridge = MAVLinkBridge(num_agents=5)
        with pytest.raises(KeyError, match="No connection"):
            bridge.get_connection(99)

    def test_global_callbacks_registered(self):
        bridge = MAVLinkBridge(num_agents=1)
        cb = MagicMock()
        bridge.on_message("HEARTBEAT", cb)
        assert "HEARTBEAT" in bridge._global_callbacks
        assert cb in bridge._global_callbacks["HEARTBEAT"]

    def test_fault_hook_registration(self):
        bridge = MAVLinkBridge(num_agents=1)
        hook = MagicMock()
        bridge.register_fault_hook(hook)
        assert hook in bridge._fault_hooks

    def test_broadcast_sends_to_all(self):
        bridge = MAVLinkBridge(num_agents=3)
        mock_conns = {}
        for i in range(3):
            sid = i + 1
            conn = MagicMock()
            conn.health = ConnectionHealth(is_alive=True)
            mock_conns[sid] = conn
        bridge._connections = mock_conns

        bridge.broadcast_command(400, param1=1.0)
        for conn in mock_conns.values():
            conn.send_command_long.assert_called_once()


class TestMAVLinkConnection:
    def test_not_connected_initially(self):
        conn = MAVLinkConnection(system_id=1, connection_string="udp:127.0.0.1:14550")
        assert conn.is_connected is False

    def test_callback_registration(self):
        conn = MAVLinkConnection(system_id=1, connection_string="udp:127.0.0.1:14550")
        cb = MagicMock()
        conn.on_message("HEARTBEAT", cb)
        assert "HEARTBEAT" in conn._callbacks
        assert cb in conn._callbacks["HEARTBEAT"]

    def test_send_without_connection_raises(self):
        conn = MAVLinkConnection(system_id=1, connection_string="udp:127.0.0.1:14550")
        with pytest.raises(ConnectionError):
            conn.send_command_long(400)
