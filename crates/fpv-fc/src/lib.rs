//! Betaflight Blackbox MSP v1 + MSC USB exporter & flash eraser.
//!
//! Safety red-line:
//! Only whitelisted read-only queries, `MSP_REBOOT(MSC)`, and `MSP_DATAFLASH_ERASE`
//! can ever be constructed or transmitted.

#[cfg(test)]
mod tests {
    #[test]
    fn placeholder_sanity() {
        assert_eq!(2 + 2, 4);
    }
}
