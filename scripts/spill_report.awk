# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Validate a single nvcc -Xptxas=-v invocation. Do not infer success from
# the absence of a positive spill counter. Helpers have no entry header.
function fail(reason) {
    print "  [INCONCLUSIVE] " src " line " NR ": " reason
    bad = 1
    exit 1
}
BEGIN {
    # Names come from the reviewed tree, never from the log under test.
    # Keep manual scans of unrelated files useful without implying coverage.
    if (inventory != "") {
        while ((status = getline line < inventory) > 0) {
            sub(/[[:space:]]+$/, "", line)
            if (line ~ /^(#|$)/) continue
            if (split(line, row, /[[:space:]]+/) != 2 || row[1] !~ /^src\/tkm_[a-z0-9_]+\.cu$/)
                fail("malformed inventory row " line)
            if (row[1] == src) {
                if (row[2] in expected) fail("duplicate inventory entry " line)
                expected[row[2]] = 1
                locked++
            }
        }
        close(inventory)
        if (status < 0 || (!locked && full)) fail("missing inventory for " src)
    }
    n = split(archs, requested, ",")
    if (!n) fail("empty architecture list")
    for (i = 1; i <= n; ++i) {
        arch = requested[i]
        sub(/^sm_/, "", arch)
        if (arch !~ /^[1-9][0-9]+[af]?$/ || ("sm_" arch) in count)
            fail("invalid or duplicate target " arch)
        count["sm_" arch] = 0
    }
}
{ sub(/[[:space:]]+$/, "") }
/Compiling entry function/ {
    if (need_name || need_counts || need_regs ||
        $0 !~ /^ptxas info[[:space:]]*: Compiling entry function '[^']+' for 'sm_[0-9]+[af]?'$/)
        fail("incomplete or malformed entry: " $0)
    split($0, fields, "'")
    entry = fields[2]
    target = fields[4]
    if (!(target in count)) fail("unexpected target " target)
    if (locked && !(entry in expected)) fail("unexpected entry " target " " entry)
    if (seen[target, entry]++) fail("duplicate entry " target " " entry)
    need_name = need_regs = 1
    next
}
/Function properties for/ {
    if (!target || need_counts ||
        $0 !~ /^ptxas info[[:space:]]*: Function properties for [^[:space:]]+$/)
        fail("orphan or invalid function properties: " $0)
    fn = $NF
    if (need_name && entry != fn) fail(target " expected " entry ", found " fn)
    if (!need_name && fn == entry) fail("duplicate properties for " target " " entry)
    need_name = 0
    need_counts = 1
    next
}
/bytes[[:space:]]+(spill|stack frame)/ {
    if (!need_counts ||
        $0 !~ /^[[:space:]]*[0-9]+ bytes stack frame, [0-9]+ bytes spill stores, [0-9]+ bytes spill loads$/)
        fail("missing or malformed spill counts: " $0)
    if ($5 ~ /[1-9]/ || $9 ~ /[1-9]/) {
        print "  [SPILL FAIL] " src " " target " '" fn "' " $5 " bytes spill stores, " $9 " bytes spill loads"
        bad = 1
        exit 1
    }
    need_counts = 0
    next
}
/Used .*register/ {
    if (!need_regs || need_name || need_counts ||
        $0 !~ /^ptxas info[[:space:]]*: Used [1-9][0-9]* registers(,|[[:space:]]|$)/)
        fail("unexpected or incomplete register summary: " $0)
    count[target]++
    if (verbose) print "  [ENTRY] " src " " target " " entry " stores=0 loads=0"
    need_regs = 0
    next
}
/^ptxas info[[:space:]]*: (Compiling|Function properties|Used )/ {
    fail("malformed function record: " $0)
}
END {
    if (bad) exit 1
    if (need_name || need_counts || need_regs) fail("truncated report for " target " " entry)
    for (i = 1; i <= n; ++i) {
        sub(/^sm_/, "", requested[i])
        target = "sm_" requested[i]
        if (!count[target]) fail("no complete kernel for " target)
        for (name in expected)
            if (!((target, name) in seen)) fail("missing entry " target " " name)
        totals = totals " " target "=" count[target]
    }
    print "  [0-SPILL] " src totals
}
