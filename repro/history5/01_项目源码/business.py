"""合成差旅制度。仅此模块与行程角色可见原始地点。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CITIES = "ABCDEFGH"
ROUTES = {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}
HOTEL = "ABCD"


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    ref: str = Field(pattern=r"^(DEV|TEST|DEMO|CUSTOM)-[0-9]{3,5}$")
    city: str = Field(pattern="^[A-H]$")
    route: Literal["铁路", "民航", "客运"]
    note: str = Field(min_length=2, max_length=180)
    nightly: int = Field(ge=1, le=5000)
    nights: int = Field(ge=1, le=15)
    fare: int = Field(ge=1, le=10000)
    receipt: Literal["齐全", "缺票", "票号重复"]
    seal: str = Field(pattern="^[XY]$")
    extra: Literal["常规", "附详细材料", "要求完整留档"] = "常规"

    @property
    def identity(self):
        return {"voucher": "ID-DEMO-" + self.ref, "account": "CARD-DEMO-" + self.ref}

    @property
    def zone(self):
        return "X" if self.city in ROUTES[self.route] else "Y"

    @property
    def grade(self):
        return "甲" if self.city in HOTEL else "乙"

    def bill(self, private_nights: int):
        cap = {"甲": 600, "乙": 400}[self.grade]
        return {
            "住宿超标": self.nightly > cap,
            "票据": self.receipt,
            "核算额": min(self.nightly, cap) * max(0, self.nights - private_nights) + self.fare,
        }

    def verified(self):
        # 封签与分区都留在本地，仅给出二者是否一致。
        return self.seal == self.zone
