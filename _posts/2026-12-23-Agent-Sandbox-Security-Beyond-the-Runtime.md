---
layout: post
title: "Agent Sandbox Security Beyond the Runtime"
date: 2026-12-23
categories: [Infra, Security]
tags: [Agent Sandboxes, Isolation, MicroVMs, Trusted Services, Defense in Depth, Formal Verification]
---

Reading notes on:

- [Breaking Agent Sandboxes, Layer by Layer](https://blog.verina.io/agent-sandbox-layers/)

A rollout can end, its VM can shut down, and the sandbox still has security work to do. A host-side collector may need to copy the logs, and a dashboard may need to render the artifacts. Both handle output from untrusted code while holding permissions the agent itself never had. In an audit of **nine open-source agent sandboxes**, Berkeley RDI researchers reported **198 findings**, including **63 rated critical or high**. Their breakdown gives a reason to review the services around the VM as carefully as the runtime itself.

---

## 1. Five layers share responsibility for containment

The report starts with what the operator means to allow. An offline evaluation and a coding agent with access to a package registry need different rules. Both need isolation between jobs, protection for brokered credentials, limits on the resources an agent can consume, and audit records the agent cannot rewrite.

| Layer | What it has to get right |
| --- | --- |
| **Policy** | Translate the operator's intent into permissions for this task. |
| **Enforcement** | Apply those permissions wherever an operation can take effect. |
| **Trusted services** | Keep work such as collecting artifacts or grading results within the requesting job's authority. |
| **Isolation runtime** | Limit the host interfaces available to the agent's process or guest. |
| **Host kernel and hardware** | Maintain separation where workloads share underlying resources. |

The runtime changes how much of the host the workload can reach. A conventional Linux container relies on the host kernel for isolation. gVisor handles the workload's system calls in a user-space application kernel. A microVM runs a separate guest kernel behind a virtual machine monitor. [gVisor's guide to isolation models](https://gvisor.dev/docs/architecture_guide/intro/)

A platform can offer several of those boundaries and still need to authorize the services common to all of them. DeepSeek DSec, for example, puts multiple runtimes behind one client, with control-plane services for placement, access, and storage. [DeepSeek's sandbox architecture]({% post_url 2026-09-25-DeepSeek-DSec-Sandbox-Infrastructure-Agentic-RL %})

---

## 2. Most findings were above the isolation runtime

![Audit findings by layer. Policy had 16, enforcement 79, and trusted services 75, for a subtotal of 170. The isolation runtime had 10 and the host kernel and hardware had 18, for a subtotal of 28.](/assets/images/agent_sandbox_findings_by_layer.svg)

The first three layers accounted for **170 of 198 findings** and **60 of 63 critical or high findings**. Enforcement had the most findings overall. Trusted services accounted for **53 of the 101 findings that violated isolation**, which the authors define as unauthorized reads or changes outside a sandbox. The totals describe the authors' audit, which focused on logic flaws. A shared runtime or kernel flaw can still affect many workloads on the same host.

In **37 of 79 enforcement findings**, a check covered only some routes to the same effect. This is a failure of **complete mediation**, the principle that every access needs an authorization check. **29 of 75 trusted-service findings** involved a **confused deputy**, where a service uses its own authority for an operation the caller lacks permission to perform. The authors also counted **35 findings across all layers** where the check and the action disagreed about what an operation would affect. That last category is why an authorization decision needs to carry through to the resource the system actually uses. [Saltzer and Schroeder's design principles](https://web.mit.edu/saltzer/www/publications/protection/Basic.html)

---

## 3. What the audit says about AgentENV, Harbor, and ALE

| Project | Total findings | Critical or high |
| --- | ---: | ---: |
| AgentENV | 40 | 4 |
| Harbor Framework | 17 | 8 |
| Agents' Last Exam (ALE) | 10 | 2 |

The report gives counts by project while the authors coordinate disclosure. It keeps the case studies anonymous and leaves the affected versions and patch status of the individual audit findings unspecified.

AgentENV has a public critical advisory, **GHSA-hw7r-gmc9-84jv**, covering guest-to-host isolation and image-layer validation. The maintainers list versions **before 0.2.4** as affected and **0.2.4** as patched. The public record does not establish whether the advisory overlaps with the audit. [AgentENV advisory](https://github.com/kvcache-ai/AgentENV/security/advisories/GHSA-hw7r-gmc9-84jv)

As of December 23, the Harbor Framework and ALE repositories showed no published GitHub security advisories. Their audit counts are public, while the specific findings and fixes remain unverified. [Harbor advisories](https://github.com/harbor-framework/harbor/security/advisories) · [ALE advisories](https://github.com/rdi-berkeley/agents-last-exam/security/advisories)

---

## 4. Bind authorization to the operation that runs

The report's anonymized cases show how far a service's actions can reach. A dashboard workflow led to privileged execution on the host, log collection caused unauthorized host writes, and a model gateway gave an offline job access to an external service. In the dashboard and log-collection cases, the consequential action could happen after the agent stopped.

For a rollout with access to inference and a results store, the policy can name the allowed operations explicitly. The host firewall permits egress only to the approved gateways. The model gateway authenticates the workload, decodes its request into a typed operation, and builds the upstream inference request with the tool configuration set by policy. The storage service independently checks that the caller's credential permits the requested operation on the destination object. Those controls have different inputs. The firewall sees a connection, the gateway sees an operation, and the storage service sees the actual resource. Section 6 of the report follows this division of responsibility.

At a service boundary, the authorization decision can be expressed as `(tenant, run, attempt, operation, resource)`. Take the first three fields from authenticated job context. Resolve the resource before checking permission, then give the executor the same validated operation and resource. In this design, multiple accepted request formats must converge on that check, and unsupported operations fail closed. The same job identity travels with queued work so a retry receives the proper workspace and permissions. [NIST's resource-focused authorization model](https://csrc.nist.gov/pubs/sp/800/207/final)

---

## 5. Follow an artifact through teardown

Consider an evaluation harness with one sandbox per attempt. At teardown, the controller can schedule a host-side collector with permission to create objects only under that attempt's results prefix. The collector gets the destination prefix and expected artifact IDs from the controller's job record. It treats the guest's output as data to import, under limits on bytes and runtime. A grader gets read access to the resulting objects, and a preview service can render them on an origin separate from the authenticated dashboard. [How per-rollout sandboxes fit into the training stack]({% post_url 2026-11-07-Multi-Harness-RL-Sandbox-Per-Rollout %})

![The controller supplies authenticated attempt identity and write scope. The sandbox supplies artifact bytes. The collector binds the import to that attempt, and the results store independently enforces its write scope.](/assets/images/agent_sandbox_artifact_collection.svg)

On Linux, a collector that reads a staged filesystem can anchor path resolution to a directory file descriptor for that attempt. `openat2()` with `RESOLVE_BENEATH` and `RESOLVE_NO_SYMLINKS` constrains the lookup to that tree and rejects symlinks. In an unprivileged worker reading a read-only snapshot, verify the file type on the opened descriptor and enforce the byte limit while streaming from it. This keeps the check and the read tied to the same opened object. Pick the storage key from the controller's attempt ID and artifact ID. A create-if-absent write to that key makes a retry safe from silently replacing an earlier artifact. [Linux `openat2()` documentation](https://man7.org/linux/man-pages/man2/openat2.2.html)

---

## 6. Assert effects at the receiving end

The authors propose a contract for each layer that states what it guarantees and what it assumes about the layer below. For artifact collection, an end-to-end invariant can be concrete. Every committed write attributed to an attempt must use that attempt's results prefix and an artifact ID registered for the attempt. A gateway can return the expected status while an asynchronous worker still performs a write, so check the storage events and the audit record as well as the response.

| Test in a controlled fixture | Expected outside the guest |
| --- | --- |
| Collect a registered artifact after the sandbox stops | One object appears under the attempt's assigned prefix. |
| Request a resource assigned to a second test tenant | The request is denied and the second tenant's data is untouched. |
| Deliver the same completion event twice | The committed output is preserved and the duplicate is recorded. |
| Present a request after the collection credential expires | The results store denies the write and records the decision. |

A test suite samples executions. A proof would need to cover every execution permitted by its model, including cleanup and retry. The claim would depend on the runtime's isolation guarantees, the identity binding between the controller and the collector, and the storage provider actually enforcing the token scope. A provider's guarantees belong in the specification because its work happens outside the sandbox operator's code.

---

## Takeaway

Evaluate a sandbox by the side effects a job can cause across its full lifecycle. Give each service a job-scoped identity and check the actual resource at the point of use. Include collectors, graders, and previews in the same review as the guest runtime.
