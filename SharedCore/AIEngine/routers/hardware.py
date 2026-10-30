from typing import Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from config import settings, verify_auth, AuthenticatedUser

# Lazy-loaded hardware component getters
_cached_inspector = None
_cached_overdrive = None

def get_inspector():
    """Lazy dependency injection for HardwareInspector singleton."""
    global _cached_inspector
    if _cached_inspector is None:
        try:
            from krone.hardware.inspector import HardwareInspector
            _cached_inspector = HardwareInspector()
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Hardware inspector service unavailable: {e}"
            )
    return _cached_inspector

def get_overdrive():
    """Lazy dependency injection for HardwareOverdrive singleton."""
    global _cached_overdrive
    if _cached_overdrive is None:
        try:
            from krone.hardware.overdrive import HardwareOverdrive
            _cached_overdrive = HardwareOverdrive(settings.OVERDRIVE_PATH)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Hardware overdrive subsystem unavailable: {e}"
            )
    return _cached_overdrive

def get_monitor():
    """Lazy dependency injection for HardwareMonitor singleton."""
    try:
        from krone.hardware.dashboard import monitor_instance
        return monitor_instance
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Telemetry monitor service unavailable: {e}"
        )

router = APIRouter(prefix="/api/hardware", tags=["hardware"])

class OverdrivePayload(BaseModel):
    pagefile_gb: int = Field(ge=1, le=256, description="Target pagefile allocation size in gigabytes.")

@router.get("/scan")
def scan_hardware(inspector = Depends(get_inspector)):
    """Computes and returns hardware compute index and quantization recommendation."""
    try:
        cpi = inspector.calculate_compute_index()
        return {
            "score": cpi.score,
            "cpu_score": cpi.cpu_score,
            "gpu_score": cpi.gpu_score,
            "quantization": cpi.recommended_quantization
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to calculate hardware compute index: {e}"
        )

@router.get("/telemetry")
def get_hardware_telemetry(monitor = Depends(get_monitor)):
    """Returns full real-time telemetry for CPU, RAM, Disk, and GPU."""
    try:
        return monitor.get_full_telemetry()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to gather hardware telemetry: {e}"
        )

@router.post("/overdrive")
def activate_overdrive(
    payload: OverdrivePayload,
    overdrive = Depends(get_overdrive),
    current_user: AuthenticatedUser = Depends(verify_auth)
):
    """
    Activates OS-level memory pagefile tuning and GPU optimization.
    Requires verified developer authentication.
    """
    try:
        result = overdrive.activate(payload.pagefile_gb)
        return {
            "status": "success",
            "activated_by": current_user.user_id,
            "pagefile_gb": payload.pagefile_gb,
            "details": result
        }
    except PermissionError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrative privileges required to activate hardware overdrive."
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Overdrive execution failed: {e}"
        )
