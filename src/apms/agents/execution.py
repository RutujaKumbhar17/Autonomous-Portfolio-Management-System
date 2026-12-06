"""Execution agent: fills approved batches exactly once.

It re-derives each batch's digest and asks compliance whether that exact
content was approved, so an unapproved or altered batch cannot trade. A batch
id it has already filled is ignored (no double fills on retries).
"""
from __future__ import annotations

from ..book import Book, apply_orders
from .compliance import ApprovedBatch, ComplianceAgent


class UnapprovedBatchError(RuntimeError):
    pass


class ExecutionAgent:
    name = "execution"

    def __init__(self, compliance: ComplianceAgent):
        self._compliance = compliance
        self._filled: set[str] = set()
        self.duplicates = 0

    def execute(self, book: Book, batch: ApprovedBatch) -> tuple[Book, float, str]:
        if batch.batch_id in self._filled:
            self.duplicates += 1
            return book, 0.0, "DUPLICATE"
        if not self._compliance.is_approved(batch):
            raise UnapprovedBatchError(f"batch {batch.batch_id} is not approved as submitted")
        new, cost = apply_orders(book, batch.orders)
        new.cash -= batch.withdrawal
        self._filled.add(batch.batch_id)
        return new, cost, "FILLED"
