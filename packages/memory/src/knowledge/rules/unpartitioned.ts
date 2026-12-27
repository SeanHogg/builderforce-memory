/**
 * knowledge/rules/unpartitioned.ts — `unpartitioned`: per pack with an `allow` registry, the share of its
 * files no partition matched. Anchor (PRD 41 §C3): the pack.
 */

import { finding } from '../findingBuilder.js';
import type { NodeRef } from '../model.js';
import { compareStr } from '../refs.js';
import { defineRule } from './factRule.js';
import type { KnowledgeRuleExtra } from './knowledgeInput.js';

export const unpartitionedRule = defineRule<KnowledgeRuleExtra>({
    id: 'unpartitioned',
    version: 1,
    reads: [], // the knowledge graph and partition registries only
    scope: 'global',
    extraInputs: ['knowledge'],
    derive: ({ extra: { knowledge: k } }) => {
        const groups = new Map<string, { total: number; loose: NodeRef[] }>();
        for (const [pack, reg] of k.registries) if (reg.allow) groups.set(pack, { total: 0, loose: [] });
        if (!groups.size) return [];
        for (const node of k.graph.nodes) {
            if (node.kind !== 'file') continue;
            const group = groups.get(node.pack);
            if (!group) continue;
            group.total++;
            if (node.partition === undefined) group.loose.push(node.ref);
        }
        return [...groups].sort((a, b) => compareStr(a[0], b[0])).flatMap(([pack, { total, loose }]) => {
            if (loose.length === 0) return [];
            return [finding('unpartitioned', pack, loose, 'info', {
                count: loose.length, total, share: Math.round((loose.length / total) * 100),
            }, undefined, { anchor: `pack:${pack}`, anchorKind: 'group' })];
        });
    },
});
