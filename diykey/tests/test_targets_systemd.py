# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for targets/systemd.py (no systemd, no network)."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock


from diykey.core import state
from diykey.targets import systemd


def entry(**over):
    e = {
        "name": "main",
        "mode": "macvlan",
        "iface": "dk-main",
        "parent_iface": "enP3p49s0",
        "mac": "FCECDA000001",
        "mac_display": "FC:EC:DA:00:00:01",
        "device_id": "11111111-2222-3333-4444-555555555555",
        "hostname": "diy-key-main",
        "state_dir": "/srv/diy-key/instances/main",
        "netmode": "dhcp",
        "ip": "",
        "netmask": "",
        "gateway": "",
    }
    e.update(over)
    return e


class TestNames(unittest.TestCase):
    def test_unit_name(self):
        self.assertEqual(systemd._unit_name("main"),
                         "diy-key-instance-main.service")

    def test_mac_helpers(self):
        self.assertEqual(systemd._mac_with_colons("FCECDA000001"),
                         "FC:EC:DA:00:00:01")
        mac = systemd._random_mac()
        self.assertEqual(len(mac), 12)
        self.assertTrue(mac.startswith("FCECDA"))
        int(mac, 16)

    def test_state_dir_is_out_of_the_checkout(self):
        self.assertEqual(systemd.INSTANCES_DIR, "/var/lib/diy-key")


class TestBuildUnit(unittest.TestCase):
    def test_dhcp_macvlan_unit(self):
        unit = systemd._build_unit(entry())
        self.assertIn("[Unit]", unit)
        self.assertIn("Description=AI Key emulator instance 'main' (macvlan)", unit)
        self.assertIn("WorkingDirectory=" + systemd.PROJECT_DIR, unit)
        self.assertIn("ip link add link enP3p49s0 name dk-main "
                      "address FC:EC:DA:00:00:01 type macvlan mode bridge", unit)
        self.assertIn("dhclient -1", unit)
        self.assertIn("-cf /srv/diy-key/instances/main/dhclient.conf", unit)
        self.assertNotIn("--guid", unit)
        self.assertIn("--state-dir /srv/diy-key/instances/main", unit)
        self.assertIn("--mac FCECDA000001", unit)
        self.assertIn("--device-id 11111111-2222-3333-4444-555555555555", unit)
        self.assertIn("EnvironmentFile=-/srv/diy-key/instances/main/diykey.env", unit)
        self.assertIn("After=network-online.target postgresql.service", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("RestartSec=5", unit)
        self.assertIn("KillMode=control-group", unit)
        self.assertIn("WantedBy=multi-user.target", unit)

    def test_old_entry_guid_is_not_passed_or_dropped(self):
        # Protect resolves the guid itself; an old registry entry's guid stays as it was.
        e = entry(guid="00000000-0000-4000-8000-000000000002")
        unit = systemd._build_unit(e)
        self.assertNotIn("--guid", unit)
        self.assertNotIn(e["guid"], unit)
        self.assertEqual(e["guid"], "00000000-0000-4000-8000-000000000002")

    def test_entry_without_guid_gets_none(self):
        e = entry()
        systemd._build_unit(e)
        self.assertNotIn("guid", e)

    def test_static_unit_uses_prefix(self):
        unit = systemd._build_unit(entry(
            netmode="static", ip="192.0.2.50", netmask="255.255.255.0"))
        self.assertIn("ip addr add 192.0.2.50/24 dev dk-main", unit)
        self.assertNotIn("dhclient", unit)

    def test_static_with_gateway(self):
        unit = systemd._build_unit(entry(
            netmode="static", ip="192.0.2.50", netmask="255.255.0.0",
            gateway="192.0.2.1"))
        self.assertIn("ip addr add 192.0.2.50/16 dev dk-main", unit)
        self.assertIn("ip route add default via 192.0.2.1 dev dk-main", unit)

    def test_paths_with_spaces_are_quoted(self):
        unit = systemd._build_unit(entry(state_dir="/srv/with space/x"))
        self.assertIn("'/srv/with space/x'", unit)

    def test_prepare_state_writes_dhclient_conf(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        systemd._prepare_state(entry(state_dir=d))
        with open(os.path.join(d, "dhclient.conf")) as f:
            self.assertEqual(f.read(), 'send host-name "diy-key-main";\n')

    def test_prepare_state_skips_static(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        systemd._prepare_state(entry(state_dir=d, netmode="static"))
        self.assertFalse(os.path.exists(os.path.join(d, "dhclient.conf")))


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_dir = systemd.INSTANCES_DIR
        self._orig_reg = systemd.REGISTRY_PATH
        systemd.INSTANCES_DIR = self.d
        systemd.REGISTRY_PATH = os.path.join(self.d, "registry.json")
        self.addCleanup(self._restore)

    def _restore(self):
        systemd.INSTANCES_DIR = self._orig_dir
        systemd.REGISTRY_PATH = self._orig_reg

    def test_roundtrip(self):
        reg = {"main": entry()}
        systemd._save_registry(reg)
        self.assertEqual(systemd._load_registry(), reg)
        with open(systemd.REGISTRY_PATH) as f:
            self.assertEqual(json.load(f)["main"]["iface"], "dk-main")

    def test_missing_registry_is_empty(self):
        self.assertEqual(systemd._load_registry(), {})

    def test_corrupt_registry_fails_loudly(self):
        with open(systemd.REGISTRY_PATH, "w") as f:
            f.write("{oops")
        with self.assertRaises(RuntimeError):
            systemd._load_registry()


class TestGuards(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_dir = systemd.INSTANCES_DIR
        self._orig_reg = systemd.REGISTRY_PATH
        systemd.INSTANCES_DIR = os.path.join(self.d, "instances")
        systemd.REGISTRY_PATH = os.path.join(self.d, "registry.json")
        self.addCleanup(self._restore)

    def _restore(self):
        systemd.INSTANCES_DIR = self._orig_dir
        systemd.REGISTRY_PATH = self._orig_reg

    def test_bad_name_rejected_before_any_side_effect(self):
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("this-name-is-way-too-long")
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("bad name")

    def test_destroy_unknown(self):
        with self.assertRaises(systemd.InstanceError):
            systemd.destroy_instance("nope")

    def test_destroy_physical_refused(self):
        systemd._save_registry({"phys": entry(mode="physical")})
        with self.assertRaises(systemd.InstanceError):
            systemd.destroy_instance("phys")

    def _destroy_with(self, state_dir, keep_state=False):
        os.makedirs(state_dir, exist_ok=True)
        marker = os.path.join(state_dir, "adopt_state.json")
        with open(marker, "w") as f:
            f.write("{}")
        systemd._save_registry({"main": entry(state_dir=state_dir)})
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_unit_path",
                                  return_value=os.path.join(self.d, "unit.service")):
            systemd.destroy_instance("main", keep_state=keep_state)
        return marker

    def test_destroy_removes_owned_state(self):
        marker = self._destroy_with(os.path.join(self.d, "instances", "main"))
        self.assertFalse(os.path.exists(marker))

    def test_destroy_keeps_external_state(self):
        marker = self._destroy_with(os.path.join(self.d, "shared-state"))
        self.assertTrue(os.path.exists(marker))

    def test_destroy_keep_state_keeps_owned_state(self):
        marker = self._destroy_with(os.path.join(self.d, "instances", "main"), keep_state=True)
        self.assertTrue(os.path.exists(marker))
        self.assertNotIn("main", systemd._load_registry())

    def test_refresh_leaves_registry_guid_untouched(self):
        old = {"main": entry(guid="00000000-0000-4000-8000-000000000002")}
        systemd._save_registry(old)
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_write_and_start_unit") as write:
            systemd.refresh_instance("main")
        self.assertEqual(systemd._load_registry(), old)
        self.assertNotIn("--guid", systemd._build_unit(write.call_args[0][0]))

    def test_refresh_does_not_mint_a_guid(self):
        systemd._save_registry({"main": entry()})
        with mock.patch.object(systemd, "_systemctl"), \
                mock.patch.object(systemd, "_write_and_start_unit"):
            systemd.refresh_instance("main")
        self.assertNotIn("guid", systemd._load_registry()["main"])


class TestCreateIdentity(unittest.TestCase):
    """create_instance is the migration path for an already-adopted device."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self._orig_dir = systemd.INSTANCES_DIR
        self._orig_reg = systemd.REGISTRY_PATH
        systemd.INSTANCES_DIR = os.path.join(self.d, "instances")
        systemd.REGISTRY_PATH = os.path.join(self.d, "registry.json")
        self.addCleanup(self._restore)
        self._patches = [
            mock.patch.object(systemd, "_iface_exists", return_value=True),
            mock.patch.object(systemd, "_write_and_start_unit"),
            mock.patch.object(systemd, "_get_ip_on_iface", return_value="192.0.2.9"),
            mock.patch.object(systemd.config, "load_config",
                              return_value=dict(systemd.config.DEFAULTS)),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def _restore(self):
        systemd.INSTANCES_DIR = self._orig_dir
        systemd.REGISTRY_PATH = self._orig_reg

    def test_reuses_supplied_identity_and_state(self):
        state = os.path.join(self.d, "kept-state")
        e = systemd.create_instance("main", parent_iface="eth0",
                                             mac="fc:ec:da:00:00:01", device_id="dev-1",
                                             state_dir=state)
        self.assertEqual(e["mac"], "FCECDA000001")
        self.assertEqual(e["mac_display"], "FC:EC:DA:00:00:01")
        self.assertEqual(e["device_id"], "dev-1")
        self.assertEqual(e["state_dir"], os.path.abspath(state))
        self.assertEqual(e["iface"], "dk-main")
        self.assertEqual(e["ip"], "192.0.2.9")

    def test_fresh_identity_defaults(self):
        e = systemd.create_instance("two", parent_iface="eth0")
        self.assertTrue(e["mac"].startswith(systemd.config.UBNT_OUI))
        self.assertEqual(len(e["mac"]), 12)
        self.assertEqual(len(e["device_id"]), 36)  # uuid4
        self.assertNotIn("guid", e)
        self.assertEqual(e["state_dir"],
                         os.path.join(systemd.INSTANCES_DIR, "two"))

    def test_invalid_mac_rejected(self):
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("bad", parent_iface="eth0", mac="nope")

    def test_duplicate_rejected(self):
        systemd.create_instance("dup", parent_iface="eth0")
        with self.assertRaises(systemd.InstanceError):
            systemd.create_instance("dup", parent_iface="eth0")


class TestStateMove(unittest.TestCase):
    """core/state.py: a pre-v2 folder inside the checkout moves once and is followed after."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.legacy = os.path.join(root, "checkout", "stage1_http")
        self.legacy_instances = os.path.join(root, "checkout", "instances")
        self.state_root = os.path.join(root, "var-lib")
        for name, value in (("LEGACY_DEFAULT", self.legacy), ("LEGACY_INSTANCES", self.legacy_instances),
                            ("STATE_ROOT", self.state_root)):
            patcher = mock.patch.object(state, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(state, "default_dir", return_value=os.path.join(self.state_root, "default"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _adopted(self, path):
        os.makedirs(path)
        for name, text in (("adopt_state.json", '{"token": "t"}'), ("server.crt", "C"), ("server.key", "K")):
            with open(os.path.join(path, name), "w") as f:
                f.write(text)

    def test_moves_once_and_is_followed(self):
        self._adopted(self.legacy)
        new = state.settle(None)
        self.assertEqual(new, os.path.join(self.state_root, "default"))
        with open(os.path.join(new, "server.key")) as f:
            self.assertEqual(f.read(), "K")
        self.assertFalse(os.path.exists(os.path.join(self.legacy, "server.key")))
        # A unit that still names the old folder ends up in the new one.
        self.assertEqual(state.settle(self.legacy), new)
        self.assertEqual(state.current_default(), new)

    def test_instance_folder_goes_under_the_root(self):
        old = os.path.join(self.legacy_instances, "lab")
        self._adopted(old)
        with open(os.path.join(old, "diykey.env"), "w") as f:
            f.write("DIYKEY_FACE=0\n")
        new = state.settle(old)
        self.assertEqual(new, os.path.join(self.state_root, "lab"))
        # The old unit's EnvironmentFile still reads the settings, now through a link.
        with open(os.path.join(old, "diykey.env")) as f:
            self.assertEqual(f.read(), "DIYKEY_FACE=0\n")
        self.assertTrue(os.path.islink(os.path.join(old, "diykey.env")))

    def test_never_merges_into_existing_state(self):
        self._adopted(self.legacy)
        self._adopted(os.path.join(self.state_root, "default"))
        self.assertEqual(state.settle(None), os.path.abspath(self.legacy))
        self.assertTrue(os.path.exists(os.path.join(self.legacy, "server.key")))

    def test_a_fresh_key_starts_in_the_new_place(self):
        self.assertEqual(state.settle(None), os.path.join(self.state_root, "default"))

    def test_an_explicit_folder_elsewhere_is_used_as_given(self):
        other = os.path.join(self.tmp.name, "state")
        self.assertEqual(state.settle(other), other)

    def test_the_registry_moves_with_its_instances(self):
        self._adopted(os.path.join(self.legacy_instances, "lab"))
        with open(os.path.join(self.legacy_instances, "registry.json"), "w") as f:
            json.dump({"lab": {"state_dir": os.path.join(self.legacy_instances, "lab")}}, f)
        with mock.patch.object(systemd, "INSTANCES_DIR", self.state_root), \
                mock.patch.object(systemd, "REGISTRY_PATH", os.path.join(self.state_root, "registry.json")):
            reg = systemd._load_registry()
        self.assertEqual(reg["lab"]["state_dir"], os.path.join(self.state_root, "lab"))
        self.assertTrue(os.path.exists(os.path.join(self.legacy_instances, "registry.json.moved")))


if __name__ == "__main__":
    unittest.main()
