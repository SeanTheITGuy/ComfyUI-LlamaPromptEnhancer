# ComfyUI Llama Prompt Enhancer

A ComfyUI custom node that uses an OpenAI-compatible chat-completions
endpoint to expand simple image or video requests into detailed
generation prompts.

The node is designed around `llama.cpp`, but can also work with other
servers that expose a compatible `/v1/chat/completions` API. Optional
bearer-token authentication is supported for endpoints that require an
API key.

## Features

-   Prompt enhancement can be enabled or bypassed directly on the node.
-   Separate prompt modes for:
    -   Flux / Krea2 / ZIT natural-language image prompts
    -   MiniMax H3 video prompts
-   Selectable visual style.
-   Adjustable temperature, maximum token count, timeout, and seed.
-   Optional API key authentication.
-   H3 first-frame and last-frame image conditioning.
-   Automatic H3 mode selection:
    -   T2V when no frame is supplied
    -   I2V when only a first frame is supplied
    -   L2V when only a last frame is supplied
    -   FL2V when both first and last frames are supplied
-   Frame images are encoded and sent to multimodal-capable endpoints as
    image data URLs.
-   Uses external system-prompt files, making the enhancement
    instructions easy to customize.

## Installation

Clone or copy the custom node into your ComfyUI `custom_nodes`
directory.

For example:

``` bash
cd ComfyUI/custom_nodes
git clone <repository-url>
```

Restart ComfyUI after installation.

The node uses `requests` and, for image-aware H3 enhancement, Pillow. If
Pillow is not already available in your ComfyUI environment:

``` bash
pip install Pillow
```

## Inputs

### `enhance_prompt`

Enables or disables prompt enhancement.

When disabled, the node returns `user_prompt` unchanged and does not
contact the server.

### `server_url`

Base URL of the OpenAI-compatible server.

Example:

``` text
http://127.0.0.1:8080
```

The node sends requests to:

``` text
/v1/chat/completions
```

### `api_key`

Optional API key for authenticated endpoints.

If this field contains a value, the node sends it as a bearer token:

``` text
Authorization: Bearer <api_key>
```

If the field is empty or contains only whitespace, no `Authorization`
header is sent. This allows the same node to work with both
authenticated services and ordinary unauthenticated `llama.cpp` servers.

### `user_prompt`

The basic image or video request to expand.

Example:

``` text
a golden retriever running through a field at sunset
```

### `prompt_type`

Selects the system prompt and enhancement behavior.

Current modes:

-   `Flux / Krea2 / ZIT (natural language)`
-   `LTX / H3 (video)`

The corresponding system prompts are loaded from the node's `prompts`
directory.

### `style`

Preferred visual style supplied to the prompt enhancer.

Available values:

-   Photographic
-   Fantasy
-   Anime
-   Portrait
-   Landscape
-   Product Photo
-   Concept Art
-   Undefined

### `temperature`

Sampling temperature sent to the language model.

Default: `0.10`

### `max_tokens`

Maximum number of tokens the language model may generate.

Default: `1024`

### `timeout`

HTTP request timeout in seconds.

Default: `60`

### `seed`

Seed sent to compatible servers for reproducible language-model
sampling.

Default: `42`

### `first_frame`

Optional ComfyUI `IMAGE` input used by the H3 video prompt mode.

When supplied without `last_frame`, the node treats the request as I2V
and instructs the language model to treat this image as the
authoritative initial state of the video.

### `last_frame`

Optional ComfyUI `IMAGE` input used by the H3 video prompt mode.

When supplied without `first_frame`, the node treats the request as L2V
and asks the language model to construct a plausible sequence that
converges on this final state.

When both `first_frame` and `last_frame` are supplied, the node operates
in FL2V mode and asks the model to reason about the visual change
between the two temporal anchors.

The frame inputs are intentionally ignored when using the Flux / Krea2 /
ZIT image-prompt mode.

## Output

### `enhanced_prompt`

A `STRING` containing the expanded prompt returned by the language
model.

If enhancement is disabled, this is simply the original `user_prompt`.

## Server Requirements

The server must expose an OpenAI-compatible chat-completions endpoint:

``` text
/v1/chat/completions
```

A typical request contains:

``` json
{
  "model": "default",
  "messages": [
    {
      "role": "system",
      "content": "..."
    },
    {
      "role": "user",
      "content": "..."
    }
  ],
  "temperature": 0.1,
  "max_tokens": 1024,
  "seed": 42
}
```

For H3 modes using frame images, the user message uses OpenAI-compatible
multimodal content containing text plus one or two `image_url` entries.

The server therefore needs vision/multimodal support if you want the
prompt enhancer to inspect H3 first or last frames.

## Authentication

Authentication is optional.

For a normal local or remote `llama.cpp` server that does not require
authentication, leave `api_key` blank.

For an authenticated OpenAI-compatible endpoint, enter the key in
`api_key`. The request will include:

``` text
Authorization: Bearer YOUR_API_KEY
```

The API key is not added to the JSON request body.

## Prompt Files

System prompts are stored in the `prompts` directory:

``` text
prompts/
├── flux.txt
└── h3.txt
```

`flux.txt` controls natural-language still-image prompt enhancement.

`h3.txt` controls MiniMax H3 video prompt enhancement.

These files can be edited independently of the Python node if you want
to tune the enhancer's behavior.

## Notes

The H3 frame inputs are treated as temporal anchors rather than ordinary
character or style reference images. The enhancer uses them to
understand the initial and/or final state of the requested video and
writes a prompt describing the motion and continuity required between
those states.

Images sent to the language model are converted to JPEG data URLs. Large
images are resized before transmission to keep requests manageable.

Connection failures, timeouts, invalid JSON responses, and other request
errors are returned through the node's string output as `ERROR:`
messages.
