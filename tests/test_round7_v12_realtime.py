"""Round 7 tests: v12 realtime speech recognition, 60 ms endpoint, v4 neural detector."""

import asyncio

from vaanistream.config import canonical_mode
from vaanistream.pipeline import PipelineMode, VoicePipeline, marathi_question_particle_final
from vaanistream.stt_realtime import classify_partial, realtime_ws_url


def test_v12_mode_aliases_and_previous_modes_still_parse() -> None:
    assert canonical_mode("v12") == "vaanistream_v12"
    assert canonical_mode("pipeline_v12") == "vaanistream_v12"
    assert PipelineMode.parse("v12") == PipelineMode.VAANISTREAM_V12
    assert PipelineMode.parse("v11") == PipelineMode.VAANISTREAM_V11
    assert PipelineMode.parse("v10") == PipelineMode.VAANISTREAM_V10


def test_v12_uses_v4_neural_detector_with_60ms_endpoint() -> None:
    v12 = VoicePipeline(mode="v12", mock=True)
    assert v12.vad_backend == "neural_v4"
    assert v12.vad.config.early_pause_ms == 60
    v11 = VoicePipeline(mode="v11", mock=True)
    assert v11.vad_backend == "neural_v4"
    assert v11.vad.config.early_pause_ms == 90
    v11.set_mode("v12")
    assert v11.vad_backend == "neural_v4"
    v11.set_mode("v10")
    assert v11.vad_backend == "neural_v4"


def test_v12_marathi_question_particle_decided_locally() -> None:
    text = "माझा electricity bill due date क्या है? late fee लागेल का?"
    assert marathi_question_particle_final(text)
    v12 = VoicePipeline(mode="v12", mock=True)
    decision = v12._local_turn_decision(text)
    assert decision is not None and decision.complete
    v11 = VoicePipeline(mode="v11", mock=True)
    assert v11._local_turn_decision(text) is None


def test_v12_terminal_request_words_decided_locally() -> None:
    v12 = VoicePipeline(mode="v12", mock=True)
    for text in (
        "कल सुबह नौ बजे के लिए एक कैब बुक करनी है एयरपोर्ट के लिए",
        "ನನ್ನ ರಿಫಂಡ್ ಇನ್ನೂ ಬರಲಿಲ್ಲ ಯು ಪಿ ಐ ರಿವರ್ಸಲ್ ಸ್ಟೇಟಸ್ ಹೇಳಿ ಪ್ಲೀಸ್",
        "ਕੱਲ੍ਹ ਸ਼ਾਮ ਡਾਕਟਰ ਅਪੋਇੰਟਮੈਂਟ ਬੁੱਕ ਕਰਨੀ ਹੈ ਛੇ ਵਜੇ ਸਲਾਟ ਮਿਲੇਗਾ",
    ):
        decision = v12._local_turn_decision(text)
        assert decision is not None and decision.complete, text


def test_v12_hesitations_still_held_locally() -> None:
    v12 = VoicePipeline(mode="v12", mock=True)
    for text in (
        "भाई Redis और Memcast में, मतलब",
        "order status.",
        "NA order status ఏంటి అంతే.",
        "ನನ್ನ refund ಅಂದ್ರೆ.",
        "কাল সকালে train মানে?",
        "माझा electricity bill.",
        "મારો OTP મતલબ.",
        "എന്നാലേ മോർണിംഗ് ബസ് അതു",
        "ਕੱਲ੍ਹ ਸ਼ਾਮ doctor ਮਤਲਬ",
        "ମୋ account balance ମାନେ",
    ):
        decision = v12._local_turn_decision(text)
        assert decision is not None and not decision.complete, text
        assert classify_partial(text, decision) == "hold", text


def test_partial_classifier_rejects_undecided_and_generic_scores() -> None:
    v12 = VoicePipeline(mode="v12", mock=True)
    truncated = "ମୁଁ କଣ ରି ବାଲାନ୍ସ କେନା ଅଛି ମିନି ଷ୍ଟେଟମେଣ୍ଟ ପ"
    assert classify_partial(truncated, v12._local_turn_decision(truncated)) is None
    undecided = "कल सुबह नौ बजे के लिए एक कैब बुक करनी है एयरपोर्ट के"
    assert classify_partial(undecided, v12._local_turn_decision(undecided)) is None
    cue = "কাল সকালে হাওড়া থেকে ট্রেন টিকিট লাগবে উইন্ডো সিট পাওয়া যাবে"
    assert classify_partial(cue, v12._local_turn_decision(cue)) == "complete"


def test_realtime_url_maps_odia_and_uses_manual_endpointing() -> None:
    url = realtime_ws_url("od-IN")
    assert "language_code=or-IN" in url
    assert "endpointing=manual" in url
    assert "speech-to-text-realtime" in url


def test_v12_mock_turn_reports_v4_backend() -> None:
    async def run() -> None:
        pipeline = VoicePipeline(dry_run=True, mode="v12")
        try:
            telemetry = await pipeline.run_prompt_turn(
                {
                    "id": "hi-IN-eot-redis",
                    "text": "भाई radius और memcast में क्या difference है?",
                    "language": "hi-IN",
                    "eot": True,
                }
            )
            assert telemetry.mode == "vaanistream_v12"
            assert telemetry.vad_backend == "neural_v4"
            assert telemetry.vad_ms == 60.0
        finally:
            await pipeline.aclose()

    asyncio.run(run())
