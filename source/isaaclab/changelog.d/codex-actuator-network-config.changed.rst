* Consolidated neural checkpoint preparation in ``resolve_network_config``, replacing the
  separate schema-side Torch export and ``load_onnx_model`` callback interface. Checkpoint conversion used
  a fixed CPU example batch with dynamic batch axes; runtime setup consumed ONNX only.
* Added ``RayCasterCfg.drift_seed`` to select sensor drift streams explicitly. Set different drift seeds for
  independent sensors; offsets and visualization settings no longer selected a random stream.
* Moved MLP preprocessing checks into ``validate_config``, reused actuator effort storage and paired history
  clearing, and shared the RNG initialization kernel with reset-state sampling.
* Kept MLP and LSTM as direct ``DCMotor`` subclasses with their own setup and torque application,
  sharing the clipping kernel without an intermediate network base class or torque-application helper.
