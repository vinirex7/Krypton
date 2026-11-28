# KSL2 — validation candidate, not a production release

The branch keeps the live CLI lock in place. No real orders should be sent by KSL2 yet. The signal rules in strategy.py are unchanged.

- A new live allocation records actual funded USD (positive and at most the BCB R$100 equivalent on initialization), requires a flat dedicated wallet with no orders and full free balance, and persists the allocation and equity peak. Demo state cannot be reused.
- The R$100 cap applies only to initialization. Subsequent sizing uses the current equity, including all realized gains/losses, with the original 1% LONG / 3% SHORT risk, drawdown tiers and exposure/margin filters. Do not deposit, withdraw, or trade externally during the test: external cash flows are not distinguished from trading P&L by the current executor. This is not an account-level guarantee against losses, liquidation or price gaps.
- The candidate verifies the exact protective order ID, side, quantity and trigger using an independent open-orders snapshot. On failure, preserve an adequate old stop; if no adequate stop exists, attempt a reduce-only close. Network failure can prevent both protection and closure.
- Fifteen new offline tests cover these changes. Run python -m unittest discover -s tests -v. No authenticated order or stop test is implied by passing them.
- The production permissions endpoint returned 403 for the user's key while account, positions, orders and leverage reads succeeded. Full trading permission is still unverified. Do not bypass the release gate.
- Before release: verify authenticated placement, partial fills, reduce-only protection, cancel/replace and recovery in an authorized demo; review fees, collateral, wallet/account identity and funding; rerun all tests. The candidate startup option is deliberately not wired to the live CLI yet.
