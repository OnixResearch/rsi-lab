"""Install guidance: a generic environment lesson in the system prompt, never a task leak."""
from __future__ import annotations

import unittest

from rwkv_clm_harbor.teacher import CHECKLIST_GUIDANCE, DEBUG_GUIDANCE, INSTALL_GUIDANCE, SYSTEM, TeacherProposer


class GuidanceTests(unittest.TestCase):
    def _system(self, **kw) -> str:
        """The system string the proposer would send (via the same expression ``_call`` uses)."""
        p = TeacherProposer(**kw)
        return (
            SYSTEM
            + (INSTALL_GUIDANCE if p.install_guidance else "")
            + (CHECKLIST_GUIDANCE if p.checklist_guidance else "")
            + (DEBUG_GUIDANCE if p.debug_guidance else "")
        )

    def test_off_by_default(self) -> None:
        self.assertNotIn("Dependencies:", self._system())

    def test_on_when_asked(self) -> None:
        self.assertIn("Dependencies:", self._system(install_guidance=True))

    def test_the_guidance_names_no_task_package_or_test(self) -> None:
        text = INSTALL_GUIDANCE.lower()
        for leak in ("rstan", "mcmc", "test_rstan", "kv-store", "financial", "db-wal", "terminal-bench"):
            self.assertNotIn(leak, text)

    def test_checklist_off_by_default_and_on_when_asked(self) -> None:
        p_off = TeacherProposer()
        p_on = TeacherProposer(checklist_guidance=True)
        self.assertFalse(p_off.checklist_guidance)
        self.assertTrue(p_on.checklist_guidance)

    def test_the_checklist_names_no_task_or_component(self) -> None:
        text = " ".join(CHECKLIST_GUIDANCE.lower().split())
        for leak in ("large-scale", "csv", "vim", "macro", "query-optimize", "terminal-bench", ":wq"):
            self.assertNotIn(leak, text)

    def test_the_checklist_asks_for_every_named_component(self) -> None:
        text = " ".join(CHECKLIST_GUIDANCE.lower().split())
        self.assertIn("every component the instruction names", text)
        self.assertIn("closing step", text)

    def test_the_guidance_prefers_the_distribution_package(self) -> None:
        text = INSTALL_GUIDANCE.lower()
        self.assertIn("apt-get install", text)
        self.assertIn("distribution", text)
        self.assertIn("build from source", text)

    def test_debug_guidance_is_off_by_default_and_on_when_asked(self) -> None:
        self.assertNotIn("Crashes:", self._system())
        self.assertIn("Crashes:", self._system(debug_guidance=True))

    def test_the_debug_guidance_names_nothing_from_the_task_it_was_mined_from(self) -> None:
        """Mined from the frontier teacher's traces on one carrier; none of that carrier may leak."""
        text = " ".join(DEBUG_GUIDANCE.lower().split())
        for leak in ("custom-memory-heap-crash", "heap", "user.cpp", "main.cpp", "user.h", "/app",
                     "/build", "gcc-custom", "libstdc++", "locale", "facet", "eh_alloc", "ndebug",
                     "valgrind", "test_release", "terminal-bench"):
            self.assertNotIn(leak, text)

    def test_the_debug_guidance_is_the_mined_procedure(self) -> None:
        text = " ".join(DEBUG_GUIDANCE.lower().split())
        for step in ("reproduce before you edit", "exit status", "debug symbols", "gdb -batch -ex run -ex bt",
                     "built on this machine", "patches", "fix the program's own code",
                     "rebuild every configuration"):
            self.assertIn(step, text)


if __name__ == "__main__":
    unittest.main()
