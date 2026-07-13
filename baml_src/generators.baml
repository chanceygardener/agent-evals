// Generates the python client into kgeval/baml_client (checked in).
generator python_client {
  output_type "python/pydantic"
  output_dir "../kgeval"
  version "0.223.0"
  default_client_mode "async"
}
