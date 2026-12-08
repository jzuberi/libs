from enum import Enum, auto
from typing import Any, Dict, Optional


class ApprovalState(Enum):
    """
    Lifecycle states for an ingestion task.
    NOTE: "pending" is auto-approved by DataSourceBase.run() in
    this version — there is no human gate. The states below are
    the lifecycle record, not a gate.
    """
    INIT = auto()
    PENDING = auto()
    APPROVED = auto()
    REJECTED = auto()
    APPLIED = auto()


_ALLOWED = {
    ApprovalState.INIT: {ApprovalState.PENDING, ApprovalState.APPROVED, ApprovalState.REJECTED},
    ApprovalState.PENDING: {ApprovalState.APPROVED, ApprovalState.REJECTED},
    ApprovalState.APPROVED: {ApprovalState.APPLIED, ApprovalState.REJECTED},
    ApprovalState.REJECTED: set(),
    ApprovalState.APPLIED: set(),
}


class UpdateContext:
    """
    Per-task ingestion context. Created fresh for each task in
    DataSourceBase._run_task() and cleared in a finally block,
    so a failed task cannot leak state into the next one.
    """

    def __init__(self):
        self.task_id: str = ""
        self.metadata: Dict[str, Any] = {}
        self.destination_info: Dict[str, Any] = {}
        self.approval_state: ApprovalState = ApprovalState.INIT
        self.error: Optional[str] = None

    def transition(self, new_state: ApprovalState):
        if new_state not in _ALLOWED[self.approval_state]:
            raise ValueError(
                f"illegal approval transition {self.approval_state.name} -> {new_state.name}"
            )
        self.approval_state = new_state

    def clear(self):
        self.task_id = ""
        self.metadata = {}
        self.destination_info = {}
        self.approval_state = ApprovalState.INIT
        self.error = None
