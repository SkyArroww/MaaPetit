"""Assembly entries of the refactored edition: one module per task.

Each module registers its task with the host (``agent_action``) and, inside the callback,
only constructs and injects: one L1 adapter (``l1.runtime_adapter.runtime_ops``), the L2
components over that same adapter, the L3 macros over them, then hands the L3 objects
and the decoded parameters to the L4 task function. Assembly takes no screenshot, sends
no input and writes nothing (``tests/test_next_wiring.py`` checks this with a fake L1).

``arrowpetit.agent.main`` imports only these modules; no layer imports this package.
Read-only resources (picture atlases, templates) are loaded through ``l2.cooking_resources``,
once per process, and handed to the components here; no component opens a resource path of
its own, and nothing that changes during a run is shared between callbacks.
"""
