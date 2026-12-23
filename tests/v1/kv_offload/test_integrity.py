# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the shared integrity record module.

A record binds a stored payload to the key it was stored under. A missing or
unusable record reads as absent, so the caller treats the block as a miss.
Probing refuses storage without user.* xattr support instead of letting the
tier run as a silent 100% miss.
"""

import errno
import logging
import os

import pytest

import vllm.v1.kv_offload.integrity as integrity


def test_block_checksum_binds_key_and_payload():
    a = integrity.block_checksum(b"k1", b"payload")
    assert len(a) == 16
    assert a == integrity.block_checksum(b"k1", memoryview(b"payload"))
    assert a != integrity.block_checksum(b"k2", b"payload")
    assert a != integrity.block_checksum(b"k1", b"payloae")
    # the key length prefix keeps (ab, c) and (a, bc) apart
    assert integrity.block_checksum(b"ab", b"c") != integrity.block_checksum(
        b"a", b"bc"
    )


_SLICE = integrity._SLICE_BYTES
# Three full slices and a partial last one.
_SLOT_LEN = 3 * _SLICE + _SLICE // 2


@pytest.fixture(scope="module")
def pool():
    pool = integrity.new_slot_checksum_pool()
    yield pool
    pool.shutdown()


@pytest.mark.parametrize(
    "offset", [0, _SLICE - 1, _SLICE, 2 * _SLICE + 7, 3 * _SLICE, _SLOT_LEN - 1]
)
def test_slot_checksum_detects_a_byte_flip_in_any_slice(pool, offset):
    payload = bytearray(os.urandom(_SLOT_LEN))
    clean = integrity.slot_checksum(b"k1", memoryview(payload), pool)
    assert len(clean) == 16
    assert clean == integrity.slot_checksum(b"k1", bytes(payload), pool)
    payload[offset] ^= 0x01
    assert integrity.slot_checksum(b"k1", memoryview(payload), pool) != clean


@pytest.mark.parametrize("prefix_len", [2 * _SLICE, _SLOT_LEN - 1])
def test_slot_checksum_detects_truncation(pool, prefix_len):
    payload = os.urandom(_SLOT_LEN)
    assert integrity.slot_checksum(
        b"k1", payload[:prefix_len], pool
    ) != integrity.slot_checksum(b"k1", payload, pool)


@pytest.mark.parametrize("size", [0, 7, _SLOT_LEN])
def test_slot_checksum_binds_key(pool, size):
    payload = os.urandom(size)
    assert integrity.slot_checksum(b"k1", payload, pool) != integrity.slot_checksum(
        b"k2", payload, pool
    )
    # the key length prefix keeps (ab, c) and (a, bc) apart
    assert integrity.slot_checksum(b"ab", b"c", pool) != integrity.slot_checksum(
        b"a", b"bc", pool
    )


@pytest.mark.parametrize("size", [0, 7, _SLICE, _SLOT_LEN])
def test_slot_checksum_is_the_same_without_a_pool(pool, size):
    payload = os.urandom(size)
    assert integrity.slot_checksum(b"k1", payload) == integrity.slot_checksum(
        b"k1", payload, pool
    )


def test_slot_checksum_raises_a_hash_error_of_a_pool_thread(pool, monkeypatch):
    def failing(data):
        raise MemoryError("hash failed")

    monkeypatch.setattr(integrity, "_sha256", failing)
    with pytest.raises(MemoryError, match="hash failed"):
        integrity.slot_checksum(b"k1", b"payload", pool)


def test_write_then_read_record_roundtrips(tmp_path):
    path = tmp_path / "blk.bin"
    path.write_bytes(b"x" * 64)
    integrity.write_record(str(path), b"key-1", b"x" * 64)
    assert integrity.read_record(str(path)) == (
        b"key-1",
        integrity.block_checksum(b"key-1", b"x" * 64),
    )


def test_read_record_absent_returns_none(tmp_path):
    path = tmp_path / "blk.bin"
    path.write_bytes(b"x")
    assert integrity.read_record(str(path)) is None


@pytest.mark.parametrize(
    "record",
    [
        b"short",  # shorter than the header
        b"XXXX" + bytes(1 + 2 + 16),  # bad magic
        b"KVMI" + bytes([9]) + bytes(2 + 16),  # unknown version
        # key shorter than declared
        b"KVMI" + bytes([1]) + (5).to_bytes(2, "little") + bytes(16) + b"ab",
    ],
)
def test_read_record_unusable_record_returns_none(tmp_path, record):
    path = tmp_path / "blk.bin"
    path.write_bytes(b"x")
    os.setxattr(str(path), integrity.XATTR_NAME, record)
    assert integrity.read_record(str(path)) is None


def test_read_record_propagates_non_enodata_errors(tmp_path):
    # a missing payload is a host condition, not corruption: ENOENT propagates
    with pytest.raises(FileNotFoundError):
        integrity.read_record(str(tmp_path / "missing.bin"))


def test_remove_block_removes_payload_and_logs_reason(tmp_path, caplog):
    path = tmp_path / "blk.bin"
    path.write_bytes(b"x")
    with caplog.at_level(logging.WARNING, logger=integrity.logger.name):
        integrity.remove_block(str(path), "record")
    assert not path.exists()
    assert f"integrity-record removed {path}" in caplog.text


def test_remove_block_on_missing_payload_is_silent(tmp_path, caplog):
    integrity.remove_block(str(tmp_path / "gone.bin"), "record")
    assert "integrity-" not in caplog.text


def test_probe_xattr_roundtrip_leaves_no_residue(tmp_path):
    integrity.probe_xattr(str(tmp_path))
    assert os.listdir(tmp_path) == []


def test_probe_xattr_without_support_refuses_to_start(tmp_path, monkeypatch):
    def unsupported(*a, **k):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "setxattr", unsupported)
    with pytest.raises(ValueError, match="requires user.\\* xattr support"):
        integrity.probe_xattr(str(tmp_path))
    assert os.listdir(tmp_path) == []


def test_probe_xattr_reraises_permission_errors(tmp_path, monkeypatch):
    def denied(*a, **k):
        raise OSError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "setxattr", denied)
    with pytest.raises(OSError) as exc:
        integrity.probe_xattr(str(tmp_path))
    assert not isinstance(exc.value, ValueError) and exc.value.errno == errno.EACCES
