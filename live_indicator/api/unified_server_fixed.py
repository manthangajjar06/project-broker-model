"""Production unified scanner + Job 1/Job 2 IMC live position scorer (Render & local ready)."""

from contextlib import asynccontextmanager
from pathlib import Path
import inspect
import logging

import lightgbm as lgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from imc_live_scorer import _compute_htf_context, load_imc_models, score_position
from scan_support_fixed import (
    InputError,
    WARMUP_BARS,
    build_zones,
    candidate_rows,
    detect_once,
    drop_forming_candle,
    prepare_dataframe,
    score_rows,
)
from zone_store import save_scan

LOG = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.txt"


class ScanRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    candles: list[dict] = Field(min_length=3, max_length=25_000)


class ScorePositionRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=64)
    candles: list[dict] = Field(min_length=3, max_length=25_000)
    zone_low: float
    zone_high: float
    entry: float
    sl: float | None = None
    target: float | None = None
    p_accept: float = 0.65


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model, app.state.model_error = lgb.Booster(model_file=str(MODEL_PATH)), None
    except Exception as error:
        app.state.model, app.state.model_error = None, str(error)

    app.state.j1_model, app.state.j2_model, app.state.imc_error = load_imc_models()
    yield


app = FastAPI(title="Unified Kite Demand Scanner + IMC Job 1/2", version="2.0.0", lifespan=lifespan)
cors = {
    "allow_origins": ["https://kite.zerodha.com", "http://localhost:5173", "http://127.0.0.1:5173"],
    "allow_methods": ["GET", "POST"],
    "allow_headers": ["Content-Type"],
}
if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
    cors["allow_private_network"] = True
app.add_middleware(CORSMiddleware, **cors)


@app.get("/health")
def health() -> dict:
    ok = app.state.model is not None and app.state.j1_model is not None and app.state.j2_model is not None
    return {
        "status": "ok" if ok else "degraded",
        "model_loaded": app.state.model is not None,
        "job1_loaded": app.state.j1_model is not None,
        "job2_loaded": app.state.j2_model is not None,
        "model_error": app.state.model_error,
        "imc_error": app.state.imc_error,
    }


@app.post("/scan")
def scan(request: ScanRequest) -> dict:
    try:
        dataframe, dropped = prepare_dataframe(request.candles)
        dataframe = drop_forming_candle(dataframe)
        if len(dataframe) < 3:
            return {"status": "ok", "zones": [], "meta": {"dropped_bars": dropped, "forming_bar_removed": True}}
        candidates = [c for c in detect_once(dataframe) if c["start_index"] >= WARMUP_BARS]
        zones = build_zones(dataframe, candidates, request.symbol)
    except InputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    try:
        scores = score_rows(candidate_rows(dataframe, candidates), app.state.model)
        for zone, score in zip(zones, scores):
            zone["ml"] = score
        ml_error = None
    except Exception as error:
        LOG.exception("Model scoring failed")
        for zone in zones:
            zone["ml"] = None
        ml_error = f"{type(error).__name__}: {error}"

    # Attach live Job 1 / Job 2 IMC bounce-back + safe SL/Target plan to each zone (compute HTF context ONCE!)
    imc_error = app.state.imc_error
    htf_ctx = _compute_htf_context(dataframe) if zones else None
    for zone in zones:
        try:
            p_acc = float(zone["ml"]["p_accept"]) if zone.get("ml") else 0.65
            zone["imc"] = score_position(
                dataframe,
                app.state.j1_model,
                app.state.j2_model,
                zone_low=float(zone["zone_low"]),
                zone_high=float(zone["zone_high"]),
                entry_price=float(zone["entry"]["final_entry"]),
                p_accept=p_acc,
                ctx=htf_ctx,
            )
        except Exception as exc:
            zone["imc"] = None
            imc_error = f"{type(exc).__name__}: {exc}"

    try:
        save_scan(request.symbol, zones)
    except Exception:
        LOG.exception("Zone history save failed")

    return {
        "status": "ok",
        "symbol": request.symbol,
        "zones": zones,
        "meta": {
            "dropped_bars": dropped,
            "warmup_bars": WARMUP_BARS,
            "last_closed_at": dataframe["timestamp"].iloc[-1].tz_localize("Asia/Kolkata").isoformat(),
            "ml_error": ml_error,
            "imc_error": imc_error,
        },
    }


@app.post("/score-position")
def score_custom_position(request: ScorePositionRequest) -> dict:
    """Re-score bounce-back probability & SL sweep alert live when user moves Entry/SL/Target on Kite."""
    try:
        dataframe, _ = prepare_dataframe(request.candles)
        dataframe = drop_forming_candle(dataframe)
        if len(dataframe) < 3:
            raise HTTPException(status_code=422, detail="Not enough closed candles")
    except InputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    res = score_position(
        dataframe,
        app.state.j1_model,
        app.state.j2_model,
        zone_low=request.zone_low,
        zone_high=request.zone_high,
        entry_price=request.entry,
        sl_price=request.sl,
        target_price=request.target,
        p_accept=request.p_accept,
    )
    return {"status": "ok", "symbol": request.symbol, "imc": res}
