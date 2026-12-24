# Muse Glimmer 1.5 30B

`./setup.sh --family muse` (experimental; Linux, two NVIDIA cards of the RTX 30 series or newer) downloads the INT4 weights with their drafter,
about 18 GB, and writes two configs. Start one with
`.venv/bin/python serve/server.py --engine speedy --config configs/mine/strata-muse.json --port 8080`. The model reads pictures and calls tools.

| | several chats | one long chat |
|---|---|---|
| Config | `strata-muse.json` | `strata-muse-1m.json` |
| Options | `--max-context 200000 --batch 8 --pool-tokens 800000 --draft-trees 1` | `--max-context 1000000 --batch 1 --pool-tokens 1000000 --draft-trees 1` |
| Chats at once | up to 8 | 1 |
| Length of a chat | 200,000 tokens; all chats that write share 800,000 on the cards | 1,000,000 tokens |
| Writing, a mix of code, edits, tools and prose, temperature 1.0 | one chat 185 tokens/s (behind 100K tokens 224), four chats 521 together, eight 811; a mix with longer edits: 250 / 689 / 946 | the same mix, one chat: 187 tokens/s (behind 100K tokens 228); behind 985,000 tokens 110 (one reply of 700 tokens, code and its explanation) |

Made and measured on 20 + 10 GB. On two rented RTX PRO 4000 Blackwell (24 GB each) one chat wrote code at 295 tokens/s, and at 156 with direct
card-to-card access switched off, which GeForce RTX 40 and 50 cards do not have (one run each). Other pairs are not tested; by the engine's own memory plan 16 + 8 GB shares 400,000 tokens and 12 + 12 GB
runs 4 chats that share 200,000. Setup writes that, and `strata-muse-1m.json` only for cards of 20 + 10 GB or more. One card, of any size, cannot
run Muse in this version.

- Stopping a server that keeps chats on disk takes a while when a chat is very long: one of 985,000 tokens is 7.5 GB, 76 s on a hard disk and 159 s while another program wrote to it. The server waits up to 120 s for it (`SPEEDY_ENGINE_FILES_WAIT_S`; 300 in `strata-muse-1m.json`), then ends the engine; the chat used last is written first.
- Chats that wait leave the cards for host memory (`--conversation-ram-gb`) and, if a folder is given, for disk (`--conversation-disk DIR`, `--conversation-disk-gb`). They go on without reading their text again.
- More chats at once: up to 32, in the config's `args`: `--batch 32 --max-context 16384 --pool-tokens 524288` (16,384 tokens a chat). On two rented 24 GB cards 32 chats wrote 1,410 tokens/s together, and all 32 coding answers we checked were right. The engine says so and stops when the cards have no room for what is asked.
- When the running replies need more than the shared room, the youngest waits until there is room again; nothing is cut.
- Reading: a new chat of 87,000 tokens gives its first token after 41 s (about 2,130 tokens/s); eight chats of 84,000 to 99,000 tokens sent at once are read and answered in 361 s, four of 161,000 to 196,000 in 397 s. A new prompt of about 4,000 tokens: 1.6 s.
- Reading gets slower as a chat grows: with `strata-muse-1m.json` 65,000 tokens take 29 s at the start of a chat, 81 s at 459,000 and 113 s at 721,000. A chat of 985,000 tokens still finds what stands at 100,000, 500,000 and 950,000; its next message has the first token after 0.9 s.
- A new message in a chat that is still kept: first token after 0.2 s with one chat, 1.5 to 2 s with four long chats at once, 3 to 4 s with eight.
- Least free memory in these tests with `--draft-trees 1`, on the 20 GB and the 10 GB card: `strata-muse.json` 7,829 MiB (while it reads a picture) and 830 MiB, `strata-muse-1m.json` 8,307 and 840 MiB. (Nothing else should use the 10 GB card; a desktop on it needs a smaller `--pool-tokens`.)
- All writing speeds here are with thinking on, at temperature 1.0, on 20 + 10 GB (two RTX 3080). They depend on the text: code and edits are faster than prose.
- `--draft-trees 1` (off without it): the drafter offers several ways on instead of one, where that is faster. The text is the same with it, without it and without the drafter, for the same seed (tested up to 100,000 tokens).

## Pictures

The model's own picture encoder runs on the 20 GB card; its weights wait in host memory. It needs no extra files, only the Python package Pillow; `"vision": false` in the config turns it off.

- Pictures come as `image_url` parts of a message, several in one message or in later turns too. (Tested with PNG as `data:` URLs.)
- A picture takes one token per 28 x 28 pixels, at most 4,096; a larger one is made smaller first. 840 x 476 is 510 tokens, 1,920 x 1,080 is 2,691. `"image_max_tokens"` (16 to 4,096) sets a lower limit.
- First token after 0.5 to 0.6 s for pictures up to 840 x 476, after 3.5 s for 1,920 x 1,080 while three other chats write. Of that the encoder takes 0.1 to 0.25 s and 1.5 s.
- While the encoder works, the other chats stand still; their texts stay the same.
- The encoder needs up to 0.45 GB of the 20 GB card for a picture of 1,920 x 1,080 (least free there: 7,829 MiB).
- A picture that was sent before is not read again in later turns.

## Answers as JSON

`response_format` (`json_object` or `json_schema`) as for the other models. The thinking is free; the answer is written under the schema's grammar, so it is valid at the first try unless it reaches `max_tokens`. Other chats beside it are not changed. While such an answer runs, all chats of the step use lines of drafts, not trees. Requests that also offer tools are not constrained. In one short test four chats wrote 461 tokens/s together without a schema, 418 with one of them under a schema, 329 with all four; one chat 187 and 136.

## A chat in a file

`"slot_save_path": "DIR"` in the config, then `POST /slots/0?action=save` or `restore` with `{"filename": "NAME"}` ([Session files](DETAILS.md#session-files-disk)).

- The file gets the chat that was used last. While a reply runs the call answers `503`. With several clients, save right after the reply you want.
- A restored chat is one more waiting chat: the next request whose text begins like it goes on from it; any other request is not touched by it. Pictures in it are kept too. Send the thinking (`reasoning_content`) back with the model's turns, as in any chat, so that it goes on at its very end.
- Refused, and the prompt is read as usual: a file of other model files, another layout or card split, a chat longer than this setup allows, a damaged or cut file (checksum over all of it).
- Size: 0.6 to 0.9 GB for a chat of 3,000 to 12,000 tokens (saved in 4 to 6 s, restored in about half a second); it depends more on how many points to go on from the chat has than on its length. `DIR` holds the chat's content; keep it private.
