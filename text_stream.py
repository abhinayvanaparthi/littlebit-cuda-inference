"""
text_stream.py - incremental, UTF-8-safe detokenization for token-by-token streaming (eval_nf4.py, server_littlebit.py).

Decoding one token at a time breaks characters whose UTF-8 bytes span several byte-level BPE tokens (emoji, CJK):
each half decodes to U+FFFD, which prints as garbage and crashes a cp1252 Windows console. TokenTextStream keeps a
short window of recent ids and emits only text that is final: the new text is held back while it still ends in an
incomplete character (U+FFFD), then released whole once the next token completes it. flush() releases whatever is
left at the end of a generation (a genuinely invalid byte sequence then appears as U+FFFD, once).
The concatenation of push() + flush() outputs equals tokenizer.decode(all_ids) for ordinary text.

console_utf8(): makes stdout/stderr UTF-8 (errors="replace") so a Windows console never raises UnicodeEncodeError.
"""
import sys


class TokenTextStream:
    def __init__(self, tokenizer, skip_special_tokens=False):
        self.tok = tokenizer
        self.skip = skip_special_tokens
        self.ids = []
        self.prefix_offset = 0      # start of the decode window (context for tokenizers whose spacing depends on it)
        self.read_offset = 0        # ids before this have been emitted

    def _decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=self.skip, clean_up_tokenization_spaces=False)

    def push(self, token_id):
        """Adds one token id; returns the newly final text ('' while a character is incomplete)."""
        self.ids.append(int(token_id))
        prefix = self._decode(self.ids[self.prefix_offset:self.read_offset])
        full = self._decode(self.ids[self.prefix_offset:])
        if len(full) > len(prefix) and not full.endswith("�"):
            self.prefix_offset, self.read_offset = self.read_offset, len(self.ids)
            return full[len(prefix):]
        return ""

    def flush(self):
        """Returns any held-back text (end of generation)."""
        if self.read_offset >= len(self.ids):
            return ""
        prefix = self._decode(self.ids[self.prefix_offset:self.read_offset])
        full = self._decode(self.ids[self.prefix_offset:])
        self.prefix_offset = self.read_offset = len(self.ids)
        return full[len(prefix):]


def console_utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
