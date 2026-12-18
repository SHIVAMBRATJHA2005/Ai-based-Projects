from pydantic import BaseModel
from typing import Optional

class LabResult(BaseModel):
    test: str
    value: float
    unit: str
    ref_low: Optional[float]
    ref_high: Optional[float]
    
    
    
    def flag(r: LabResult) -> str:
    if r.ref_low is not None and r.value < r.ref_low:
        status = "low"
    elif r.ref_high is not None and r.value > r.ref_high:
        status = "high"
    else:
        return "normal"
    # severity by how far outside the range
    span = (r.ref_high or r.value) - (r.ref_low or 0)
    dev = abs(r.value - (r.ref_low if status == "low" else r.ref_high))
    return f"{status}_marked" if span and dev / span > 0.25 else status