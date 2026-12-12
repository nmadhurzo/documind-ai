import uuid
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, String, true
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:  # imported only for type hints, avoids a circular import
    from app.models.document import Document


class User(TimestampMixin, Base):
    __tablename__ = "users"
    __table_args__ = (
        # Emails are stored lowercase so "A@x.com" and "a@x.com" can't be two accounts.
        CheckConstraint("email = lower(email)", name="email_lowercase"),
    )

    # UUID instead of 1, 2, 3...: IDs can't be guessed or enumerated.
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True)  # 320 = max email length
    # Never the password itself: a one-way hash (implemented in Phase 11).
    hashed_password: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(default=True, server_default=true())

    documents: Mapped[list["Document"]] = relationship(
        back_populates="owner",
        cascade="all, delete-orphan",
        passive_deletes=True,  # let Postgres ON DELETE CASCADE do the work
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r}>"
