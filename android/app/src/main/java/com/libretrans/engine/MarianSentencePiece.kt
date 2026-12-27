package com.libretrans.engine

import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.InputStreamReader
import java.io.Reader

class MarianSentencePiece private constructor(
    val eosTokenId: Int,
    val padTokenId: Int,
    val decoderStartTokenId: Int,
    val unkTokenId: Int,
    val encSeqLen: Int,
    val decSeqLen: Int,
    private val trieRoot: TrieNode,
    private val idToToken: Array<String?>,
) {
    private class TrieNode {
        var tokenId: Int = -1
        var score: Float = 0f
        var chars: CharArray? = null
        var children: Array<TrieNode>? = null

        fun getChild(c: Char): TrieNode? {
            val cs = chars ?: return null
            val ch = children ?: return null
            val len = cs.size
            if (len <= 8) {
                for (i in 0 until len) {
                    if (cs[i] == c) return ch[i]
                }
                return null
            }
            var lo = 0
            var hi = len - 1
            while (lo <= hi) {
                val mid = (lo + hi) ushr 1
                val mc = cs[mid]
                when {
                    mc < c -> lo = mid + 1
                    mc > c -> hi = mid - 1
                    else -> return ch[mid]
                }
            }
            return null
        }

        fun getOrPutChild(c: Char): TrieNode {
            val cs = chars
            val ch = children
            if (cs == null || ch == null) {
                val node = TrieNode()
                chars = charArrayOf(c)
                children = arrayOf(node)
                return node
            }
            var lo = 0
            var hi = cs.size - 1
            while (lo <= hi) {
                val mid = (lo + hi) ushr 1
                val mc = cs[mid]
                when {
                    mc < c -> lo = mid + 1
                    mc > c -> hi = mid - 1
                    else -> return ch[mid]
                }
            }
            val insertPos = lo
            val newCs = CharArray(cs.size + 1)
            val newCh = arrayOfNulls<TrieNode>(ch.size + 1)
            System.arraycopy(cs, 0, newCs, 0, insertPos)
            System.arraycopy(ch, 0, newCh, 0, insertPos)
            val node = TrieNode()
            newCs[insertPos] = c
            newCh[insertPos] = node
            System.arraycopy(cs, insertPos, newCs, insertPos + 1, cs.size - insertPos)
            System.arraycopy(ch, insertPos, newCh, insertPos + 1, ch.size - insertPos)
            chars = newCs
            @Suppress("UNCHECKED_CAST")
            children = newCh as Array<TrieNode>
            return node
        }
    }

    fun encode(text: String): Pair<LongArray, LongArray> {
        val cleaned = text.trim().replace(WHITESPACE_REGEX, " ")
        val normalized = if (cleaned.isEmpty()) "" else "\u2581" + cleaned.replace(' ', '\u2581')
        val ids = ArrayList<Int>(normalized.length)

        if (normalized.isNotEmpty()) {
            val n = normalized.length
            val bestScore = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
            val bestPrev = IntArray(n + 1) { -1 }
            val bestId = IntArray(n + 1) { unkTokenId }
            bestScore[0] = 0f

            for (i in 0 until n) {
                val base = bestScore[i]
                if (base == Float.NEGATIVE_INFINITY) continue
                var node = trieRoot
                var matchedAny = false
                for (j in i until n) {
                    val next = node.getChild(normalized[j]) ?: break
                    node = next
                    if (node.tokenId >= 0) {
                        matchedAny = true
                        val cand = base + node.score
                        if (cand > bestScore[j + 1]) {
                            bestScore[j + 1] = cand
                            bestPrev[j + 1] = i
                            bestId[j + 1] = node.tokenId
                        }
                    }
                }
                if (!matchedAny) {
                    val cand = base - 25f
                    if (cand > bestScore[i + 1]) {
                        bestScore[i + 1] = cand
                        bestPrev[i + 1] = i
                        bestId[i + 1] = unkTokenId
                    }
                }
            }

            var pos = n
            while (pos > 0 && bestPrev[pos] >= 0) {
                ids.add(bestId[pos])
                pos = bestPrev[pos]
            }
            ids.reverse()
        }

        val inputIds = LongArray(encSeqLen) { padTokenId.toLong() }
        val attnMask = LongArray(encSeqLen) { 0L }
        val maxContent = (encSeqLen - 1).coerceAtLeast(1)
        val count = ids.size.coerceAtMost(maxContent)
        for (i in 0 until count) {
            inputIds[i] = ids[i].toLong()
            attnMask[i] = 1L
        }
        inputIds[count] = eosTokenId.toLong()
        attnMask[count] = 1L
        return inputIds to attnMask
    }

    fun decode(tokenIds: List<Int>): String {
        val sb = StringBuilder()
        for (id in tokenIds) {
            if (id == eosTokenId || id == padTokenId || id == decoderStartTokenId) continue
            val tok = if (id in idToToken.indices) idToToken[id] else null
            if (tok == null || tok == "<pad>" || tok == "</s>" || tok == "<unk>") continue
            sb.append(tok)
        }
        return sb.toString()
            .replace('\u2581', ' ')
            .replace(WHITESPACE_REGEX, " ")
            .trim()
    }

    companion object {
        private val WHITESPACE_REGEX = Regex("\\s+")

        private fun insertPiece(root: TrieNode, piece: String, id: Int, score: Float) {
            if (piece.isEmpty()) return
            var node = root
            for (i in piece.indices) {
                node = node.getOrPutChild(piece[i])
            }
            node.tokenId = id
            node.score = score
        }

        fun load(spJsonFile: File): MarianSentencePiece {
            return runCatching { loadStreaming(spJsonFile) }.getOrElse { loadFallbackDom(spJsonFile) }
        }

        private fun loadStreaming(spJsonFile: File): MarianSentencePiece {
            var eosId = -1
            var padId = -1
            var startId = -1
            var unkId = 1
            var encLen = 64
            var decLen = 48
            val root = TrieNode()
            val idList = ArrayList<Pair<Int, String>>(65_536)
            var maxId = 0

            BufferedReader(InputStreamReader(FileInputStream(spJsonFile), Charsets.UTF_8), 64 * 1024).use { br ->
                val parser = MiniJsonStream(br)
                parser.expect('{')
                if (parser.peekNonWs() != '}') {
                    while (true) {
                        val key = parser.readString()
                        parser.expect(':')
                        when (key) {
                            "eos_token_id" -> eosId = parser.readNumber().toInt()
                            "pad_token_id" -> padId = parser.readNumber().toInt()
                            "decoder_start_token_id" -> startId = parser.readNumber().toInt()
                            "unk_token_id" -> unkId = parser.readNumber().toInt()
                            "enc_seq_len" -> encLen = parser.readNumber().toInt()
                            "dec_seq_len" -> decLen = parser.readNumber().toInt()
                            "source_pieces" -> {
                                parser.expect('[')
                                if (parser.peekNonWs() != ']') {
                                    while (true) {
                                        parser.expect('[')
                                        val piece = parser.readString()
                                        parser.expect(',')
                                        val id = parser.readNumber().toInt()
                                        parser.expect(',')
                                        val score = parser.readNumber().toFloat()
                                        parser.expect(']')
                                        insertPiece(root, piece, id, score)
                                        val next = parser.peekNonWs()
                                        if (next == ',') {
                                            parser.consume()
                                        } else {
                                            break
                                        }
                                    }
                                }
                                parser.expect(']')
                            }
                            "id_to_token" -> {
                                parser.expect('{')
                                if (parser.peekNonWs() != '}') {
                                    while (true) {
                                        val idKey = parser.readString().toInt()
                                        parser.expect(':')
                                        val tok = parser.readString()
                                        if (idKey >= 0) {
                                            if (idKey > maxId) maxId = idKey
                                            idList.add(idKey to tok)
                                        }
                                        val next = parser.peekNonWs()
                                        if (next == ',') {
                                            parser.consume()
                                        } else {
                                            break
                                        }
                                    }
                                }
                                parser.expect('}')
                            }
                            else -> parser.skipValue()
                        }
                        val next = parser.peekNonWs()
                        if (next == ',') {
                            parser.consume()
                        } else {
                            break
                        }
                    }
                }
                parser.expect('}')
            }

            if (eosId < 0 || padId < 0 || startId < 0) {
                throw IllegalStateException("Missing required SentencePiece token IDs")
            }
            val idArray = arrayOfNulls<String>(maxId + 1)
            for ((id, tok) in idList) {
                idArray[id] = tok
            }
            return MarianSentencePiece(
                eosTokenId = eosId,
                padTokenId = padId,
                decoderStartTokenId = startId,
                unkTokenId = unkId,
                encSeqLen = encLen,
                decSeqLen = decLen,
                trieRoot = root,
                idToToken = idArray,
            )
        }

        private fun loadFallbackDom(spJsonFile: File): MarianSentencePiece {
            val obj = JSONObject(spJsonFile.readText(Charsets.UTF_8))
            val eosId = obj.getInt("eos_token_id")
            val padId = obj.getInt("pad_token_id")
            val startId = obj.getInt("decoder_start_token_id")
            val unkId = obj.optInt("unk_token_id", 1)
            val encLen = obj.optInt("enc_seq_len", 64)
            val decLen = obj.optInt("dec_seq_len", 48)

            val piecesArr = obj.getJSONArray("source_pieces")
            val root = TrieNode()
            for (i in 0 until piecesArr.length()) {
                val entry = piecesArr.getJSONArray(i)
                insertPiece(root, entry.getString(0), entry.getInt(1), entry.getDouble(2).toFloat())
            }

            val idObj = obj.getJSONObject("id_to_token")
            var maxId = 0
            val tmp = ArrayList<Pair<Int, String>>(idObj.length())
            val keys = idObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val id = k.toInt()
                if (id >= 0) {
                    if (id > maxId) maxId = id
                    tmp.add(id to idObj.getString(k))
                }
            }
            val idArray = arrayOfNulls<String>(maxId + 1)
            for ((id, tok) in tmp) {
                idArray[id] = tok
            }
            return MarianSentencePiece(
                eosTokenId = eosId,
                padTokenId = padId,
                decoderStartTokenId = startId,
                unkTokenId = unkId,
                encSeqLen = encLen,
                decSeqLen = decLen,
                trieRoot = root,
                idToToken = idArray,
            )
        }
    }
}

private class MiniJsonStream(private val reader: Reader) {
    private var pushed: Int = -2
    private val sb = StringBuilder(64)

    private fun nextChar(): Int {
        if (pushed != -2) {
            val c = pushed
            pushed = -2
            return c
        }
        return reader.read()
    }

    fun peekNonWs(): Char {
        while (true) {
            val c = nextChar()
            if (c == -1) return '\u0000'
            if (c != ' '.code && c != '\n'.code && c != '\r'.code && c != '\t'.code) {
                pushed = c
                return c.toChar()
            }
        }
    }

    fun consume(): Char = nextChar().toChar()

    fun expect(expected: Char) {
        val c = peekNonWs()
        if (c != expected) {
            throw IllegalStateException("Expected '$expected' but got '$c'")
        }
        consume()
    }

    fun readString(): String {
        expect('"')
        sb.setLength(0)
        while (true) {
            val c = nextChar()
            if (c == -1) throw IllegalStateException("Unterminated JSON string")
            if (c == '"'.code) return sb.toString()
            if (c == '\\'.code) {
                when (val esc = nextChar()) {
                    '"'.code -> sb.append('"')
                    '\\'.code -> sb.append('\\')
                    '/'.code -> sb.append('/')
                    'b'.code -> sb.append('\b')
                    'f'.code -> sb.append('\u000C')
                    'n'.code -> sb.append('\n')
                    'r'.code -> sb.append('\r')
                    't'.code -> sb.append('\t')
                    'u'.code -> {
                        var codePoint = 0
                        repeat(4) {
                            val h = nextChar()
                            val digit = Character.digit(h, 16)
                            if (digit < 0) throw IllegalStateException("Invalid \\u escape")
                            codePoint = (codePoint shl 4) or digit
                        }
                        sb.append(codePoint.toChar())
                    }
                    else -> sb.append(esc.toChar())
                }
            } else {
                sb.append(c.toChar())
            }
        }
    }

    fun readNumber(): Double {
        peekNonWs()
        sb.setLength(0)
        while (true) {
            val c = nextChar()
            if (c == -1) break
            val ch = c.toChar()
            if (ch in '0'..'9' || ch == '-' || ch == '+' || ch == '.' || ch == 'e' || ch == 'E') {
                sb.append(ch)
            } else {
                pushed = c
                break
            }
        }
        return sb.toString().toDouble()
    }

    fun skipValue() {
        when (peekNonWs()) {
            '"' -> readString()
            '{' -> {
                consume()
                if (peekNonWs() != '}') {
                    while (true) {
                        readString()
                        expect(':')
                        skipValue()
                        if (peekNonWs() == ',') consume() else break
                    }
                }
                expect('}')
            }
            '[' -> {
                consume()
                if (peekNonWs() != ']') {
                    while (true) {
                        skipValue()
                        if (peekNonWs() == ',') consume() else break
                    }
                }
                expect(']')
            }
            else -> {
                while (true) {
                    val c = nextChar()
                    if (c == -1) break
                    val ch = c.toChar()
                    if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') {
                        pushed = c
                        break
                    }
                }
            }
        }
    }
}
