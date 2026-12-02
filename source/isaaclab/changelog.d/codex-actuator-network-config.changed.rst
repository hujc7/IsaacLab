* Consolidated neural checkpoint preparation in ``export_onnx_model`` and config resolution, replacing the
  separate schema-side Torch export and ``load_onnx_model`` callback interface. Runtime setup consumed ONNX only.
* Added ``RayCasterCfg.drift_seed`` to select sensor drift streams explicitly. Set different drift seeds for
  independent sensors; offsets and visualization settings no longer selected a random stream.
* Moved MLP preprocessing checks into ``validate_config``, reused actuator effort storage and paired history
  clearing, and shared the RNG initialization kernel with reset-state sampling.
